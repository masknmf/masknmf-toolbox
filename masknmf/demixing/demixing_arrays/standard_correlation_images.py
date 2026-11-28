import numpy as np
from masknmf.utils import SparseCOOTensor, is_cpu
from masknmf.arrays.array_interfaces import ArrayLike, TensorFlyWeight
import torch
from masknmf.arrays.array_utils import test_spatial_crop_effect, normalize_spatial_indexer


class StandardCorrelationImages(ArrayLike):

    def __init__(self,
                 flyweight: TensorFlyWeight,
                 fov_dims: tuple[int, int]):
        """
        see from_tensor docs for detailed parameter information
        """
        self._fov_dims = fov_dims
        self._flyweight = flyweight
        self.flyweight.validate_attributes(['spatial_compressed',
                                            'temporal_compressed',
                                            'temporal_demixed',
                                            'standard_correlation_image_mean',
                                            'standard_correlation_image_normalizer'])

        ## Caution: This tensor is "settable" (when you update self._temporal_demixed the correlation image dynamically changes).
        ## So the getter for should not just call flyweight.temporal_demixed, it should actually store its own field for this
        self._temporal_demixed = None
        self._temporal_demixed_mean = None
        self._temporal_demixed_centered_norm = None
        self.temporal_demixed = flyweight.temporal_demixed
        self._pixel_mat = torch.arange(self.shape[1]*self.shape[2], device=self.device, dtype=torch.long).reshape(
            self.shape[1], self.shape[2])
        self._ones_frames = torch.ones(
            (1, self.temporal_compressed.shape[1]), device=self.device, dtype=torch.float
        )

        self._spatial_compressed_csr = self.spatial_compressed.cpu().to_sparse_csr()

        ## Fluctuating background U @ F1 @ F2 (extrinsic, like temporal_demixed). None: images use the movie UV.
        ## When set, the images are corr(UV - U F1 F2, c); see the ``background`` setter for the math.
        self.pixel_batch_size = 100_000
        self._background = None
        self._background_mean = None
        self._background_normalizer = None
        self._temporal_compressed_mean = None  # V 1 / T, cached on first use


    @classmethod
    def from_tensors(
        cls,
        spatial_compressed: SparseCOOTensor,
        temporal_compressed: torch.Tensor,
        temporal_demixed: torch.Tensor,
        standard_correlation_image_mean: torch.Tensor,
        standard_correlation_image_normalizer: torch.Tensor,
        fov_dims: tuple[int, int],
    ):
        """
        Generates all the standard correlation images for the demixed data. It is more convenient to keep the
        correlation images in a factorized form and

        Args:
            spatial_compressed (torch.sparse_coo_tensor): shape (pixels, rank)
            temporal_compressed (torch.Tensor): shape (rank, frames)
            temporal_demixed (torch.Tensor): shape (frames, number of neural signals). This is the temporal traces matrix
            standard_correlation_image_mean (torch.Tensor): shape (pixels), the mean of spatial_compressed times temporal_compressed
            standard_correlation_image_normalizer (torch.Tensor): shape (pixels), the pixelwise l2 norm of (spatial_compressed times temporal_compressed) - movie_mean
            fov_dims (tuple[int, int]): A (fov_height, fov_width) tuple describing spatial imaging dimensions
        """
        flyweight = TensorFlyWeight(spatial_compressed=spatial_compressed,
                                    temporal_compressed=temporal_compressed,
                                    temporal_demixed=temporal_demixed,
                                    standard_correlation_image_mean=standard_correlation_image_mean,
                                    standard_correlation_image_normalizer=standard_correlation_image_normalizer)
        return cls(flyweight,
                   fov_dims)

    @classmethod
    def from_flyweight(cls,
                       flyweight: TensorFlyWeight,
                       fov_dims: tuple[int, int]):
        return cls(flyweight,
            fov_dims)

    @property
    def flyweight(self) -> TensorFlyWeight:
        return self._flyweight

    @property
    def device(self) -> torch.device | str:
        """
        This specifies what device the internal tensors used for the lazy computations are located.
        """
        return self._flyweight.device

    def to(self, new_device: str):
        if self._flyweight.device != new_device:
            self._flyweight.to(new_device)
        self._move_local_tensors(new_device)

    def _move_local_tensors(self, new_device: str):
        self._ones_frames = self._ones_frames.to(new_device)
        self._pixel_mat = self._pixel_mat.to(new_device)
        self._temporal_demixed = self._temporal_demixed.to(new_device)
        self._temporal_demixed_mean = self._temporal_demixed_mean.to(new_device)
        self._temporal_demixed_centered_norm = self._temporal_demixed_centered_norm.to(new_device)
        if self._temporal_compressed_mean is not None:
            self._temporal_compressed_mean = self._temporal_compressed_mean.to(new_device)
        if self._background is not None:
            self._background = tuple(t.to(new_device) for t in self._background)
            self._background_mean = self._background_mean.to(new_device)
            self._background_normalizer = self._background_normalizer.to(new_device)

    @property
    def temporal_demixed(self) -> torch.Tensor:
        """
        Because this tensor is settable, we do not want to default to the flyweight (in other words,
        this attribute is an 'extrinsic' property that is not really shared
        """
        return self._temporal_demixed

    @temporal_demixed.setter
    def temporal_demixed(self, new_tensor: torch.Tensor):
        if new_tensor.shape[0] != self.temporal_compressed.shape[1]:
            raise ValueError(
                f"Input temporal trace matrix has {new_tensor.shape[0]} frames"
                f"which is incompatible with the movie, which has {self.temporal_compressed.shape[1]} frames"
            )
        new_tensor = new_tensor.to(self.device)
        _temporal_demixed_var, self._temporal_demixed_mean = torch.var_mean(new_tensor, dim=0, correction=0, keepdim=True)
        self._temporal_demixed_centered_norm = torch.sqrt((_temporal_demixed_var * new_tensor.shape[0]))
        self._temporal_demixed = new_tensor

    @property
    def spatial_compressed(self) -> torch.sparse_coo_tensor:
        return self.flyweight.spatial_compressed

    @property
    def temporal_compressed(self) -> torch.Tensor:
        return self.flyweight.temporal_compressed

    @property
    def standard_correlation_image_mean(self) -> torch.Tensor:
        """Pixelwise mean of the movie the images correlate against (UV, or UV - U F1 F2 if a background is set)."""
        if self._background is not None:
            return self._background_mean
        return self.flyweight.standard_correlation_image_mean

    @property
    def standard_correlation_image_normalizer(self) -> torch.Tensor:
        """Pixelwise noise-adjusted centered norm of that movie. The flyweight always keeps the UV version."""
        if self._background is not None:
            return self._background_normalizer
        return self.flyweight.standard_correlation_image_normalizer

    @property
    def background(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """(F1, F2) of the fluctuating background U @ F1 @ F2 subtracted from the movie, or None."""
        return self._background

    @background.setter
    def background(self, value):
        """
        Set to None, (F1, F2) or (F1, F2, V F2^T). F1: (rank, r), F2: (r, num_frames). The tensors are referenced,
        not copied; setting a new background (e.g. after a ring model update) triggers a fast recomputation of the
        pixelwise mean and normalizer. V F2^T (rank, r) can be passed when the caller already has it, which skips
        the only product that touches every frame.

        Math, for pixel x with u_x the x-th row of U, w_x = u_x F1, vbar = V 1/T, mu = F2 1/T:
            movie         y_x = u_x V - w_x F2,      mean m_x = u_x vbar - w_x mu
            numerator     <y_x - m_x, c~> = u_x (V c~ - F1 (F2 c~))          (c~ centered, so m_x drops out)
            norm          ||y_x - m_x||^2 = ||u_x V_c||^2 - 2 w_x . (u_x Pm) + w_x G w_x^T
                          Pm = V F2^T - T vbar mu^T  (rank, r),   G = F2 F2^T - T mu mu^T  (r, r)
        ||u_x V_c||^2 + T sigma^2 is the squared stored normalizer, so the noise term carries over unchanged:
            normalizer_bg^2 = normalizer^2 - 2 w_x . (u_x Pm) + w_x G w_x^T
        Cost: Pm (one (rank, T) x (T, r) product unless given), then pixel batches of U @ [F1 | Pm]. Nothing of size
        (rank, T) or (pixels, T) is formed.
        """
        if value is None:
            self._background = None
            self._background_mean = None
            self._background_normalizer = None
            return
        if len(value) == 2:
            f1, f2 = value
            v_f2t = None
        elif len(value) == 3:
            f1, f2, v_f2t = value
        else:
            raise ValueError("background must be None, (F1, F2) or (F1, F2, V @ F2.T)")
        rank, num_frames = self.temporal_compressed.shape
        if f1 is None or f2 is None:
            self.background = None
            return
        if f1.ndim != 2 or f2.ndim != 2 or f1.shape[0] != rank or f2.shape[1] != num_frames or f1.shape[1] != f2.shape[0]:
            raise ValueError(f"background factors must be (rank, r) and (r, frames) = ({rank}, r), (r, {num_frames}); "
                             f"got {tuple(f1.shape)} and {tuple(f2.shape)}")
        f1, f2 = f1.to(self.device), f2.to(self.device)
        if v_f2t is not None:
            v_f2t = v_f2t.to(self.device)
            if v_f2t.shape != f1.shape:
                raise ValueError(f"V @ F2.T must have shape {tuple(f1.shape)}, got {tuple(v_f2t.shape)}")
        self._background_mean, self._background_normalizer = self._background_statistics(f1, f2, v_f2t)
        self._background = (f1, f2)

    @torch.no_grad()
    def _background_statistics(self, f1: torch.Tensor, f2: torch.Tensor, v_f2t: torch.Tensor | None):
        """Pixelwise mean and normalizer of UV - U F1 F2 (see the background setter). Returns two (pixels,) tensors."""
        v = self.temporal_compressed
        num_frames = v.shape[1]
        acc = torch.float64  # the corrections are r-dimensional per pixel; float64 guards the 1p cancellation for free
        if self._temporal_compressed_mean is None:
            self._temporal_compressed_mean = v.mean(dim=1)
        vbar = self._temporal_compressed_mean
        mu = f2.mean(dim=1)
        pm = (v @ f2.T) if v_f2t is None else v_f2t.clone()
        pm.sub_(num_frames * torch.outer(vbar, mu))                          # (rank, r)
        g = (f2.to(acc) @ f2.to(acc).T) - num_frames * torch.outer(mu.to(acc), mu.to(acc))  # (r, r)
        r = f1.shape[1]
        f1_pm = torch.cat([f1, pm], dim=1)                                    # (rank, 2r)

        u = self.spatial_compressed.coalesce()                                # rows sorted; no copy if coalesced
        rows = u.indices()[0]
        base_mean = self.flyweight.standard_correlation_image_mean
        base_norm = self.flyweight.standard_correlation_image_normalizer
        num_pixels = u.shape[0]
        mean = torch.empty(num_pixels, device=self.device, dtype=base_mean.dtype)
        norm_sq = torch.empty(num_pixels, device=self.device, dtype=acc)
        mu_acc = mu.to(acc)
        for start in range(0, num_pixels, self.pixel_batch_size):
            end = min(start + self.pixel_batch_size, num_pixels)
            lo, hi = torch.searchsorted(rows, torch.tensor([start, end], device=rows.device)).tolist()
            idx = u.indices()[:, lo:hi].clone()
            idx[0] -= start
            u_b = torch.sparse_coo_tensor(idx, u.values()[lo:hi], (end - start, u.shape[1]), is_coalesced=True)
            wz = torch.sparse.mm(u_b, f1_pm).to(acc)                          # (b, 2r)
            w, z = wz[:, :r], wz[:, r:]
            mean[start:end] = (base_mean[start:end].to(acc) - w @ mu_acc).to(mean.dtype)
            norm_sq[start:end] = (base_norm[start:end].to(acc).square()
                                  - 2.0 * (w * z).sum(dim=1)
                                  + ((w @ g) * w).sum(dim=1))
        return mean, norm_sq.clamp_(min=0).sqrt().to(base_norm.dtype)

    @property
    def shape(self) -> tuple[int, int, int]:
        """(num_frames, fov_height, fov_width)"""
        return self.temporal_demixed.shape[1], self._fov_dims[0], self._fov_dims[1]

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def dtype(self) -> torch.dtype:
        return torch.float32

    def __getitem__(
        self,
        item: int | list | np.ndarray | tuple[int | np.ndarray | slice | range],
    ) -> torch.Tensor:
        frame_indexer, item = self._parse_indices(item)

        # Step 3: Now slice the data with frame_indexer (careful: if the ndims has shrunk, add a dim)
        # Note: "frames" here are images for each neuron. These are NOT the timepoints of the signals
        c_crop = self.temporal_demixed[:, frame_indexer]
        if c_crop.ndim < self.temporal_demixed.ndim:
            c_crop = c_crop.unsqueeze(1)
        c_crop = c_crop - self._temporal_demixed_mean[:, frame_indexer]
        c_crop /= self._temporal_demixed_centered_norm[:, frame_indexer]
        c_crop.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0) #In-place

        vc_crop = self.temporal_compressed @ c_crop
        if self._background is not None:
            # (V - F1 F2) c~ without forming V - F1 F2: a rank-r correction
            vc_crop.addmm_(self._background[0], self._background[1] @ c_crop, alpha=-1.0)

        spatial = normalize_spatial_indexer(item, self.shape[1:])
        if test_spatial_crop_effect(spatial, self.shape[1:]):
            pixel_space_crop = self._pixel_mat[spatial]
            u_indices = pixel_space_crop.flatten()
            u_crop = torch.index_select(self.spatial_compressed, 0, u_indices)
            # mean_crop = torch.index_select(self.standard_correlation_image_mean, 0, u_indices)
            movie_normalizer_crop = torch.index_select(
                self.standard_correlation_image_normalizer, 0, u_indices
            )
            implied_fov = pixel_space_crop.shape
        else:
            if is_cpu(self.device):
                u_crop = self._spatial_compressed_csr
            else:
                u_crop = self.spatial_compressed
            movie_normalizer_crop = self.standard_correlation_image_normalizer
            implied_fov = self.shape[1], self.shape[2]

        """
        Now we do ((UV - Mean)/Normalizer) @ (c_centered / c_normalizer) 
        Here division is elementwise division
        Note that since c is centered, (mean / normalizer) @ (c_centered/c_normalizer) is 0, so we can omit this
        """

        product = torch.sparse.mm(u_crop, vc_crop)
        product /= movie_normalizer_crop.unsqueeze(1)
        product.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

        product = product.reshape((implied_fov[0], implied_fov[1], -1))
        return product.permute(2, 0, 1).to(self.dtype)