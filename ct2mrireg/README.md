# ct2mrireg
CT to MRI rigid (6 dof) registration, based on registration code written by Chitresh Bhushan.
Used by Brainstorm (`mri_coregister`, method `ct2mri`). Requires the Image Processing Toolbox.

## Method
- Cost: normalized mutual information (64 bins), multi-resolution (8, 4, 2 mm), rigid model.
- Masks: head masks computed automatically for both images (CT: tissue above -400 HU, largest
  connected component, so the scanner table is excluded; MRI: histogram-based head mask).
  **No skull stripping (BSE) is needed.** The skull and scalp carry most of the CT/MRI information,
  so they are kept in the cost.
- CT intensities are converted to Hounsfield units and clipped to [-1024, 2000] for registration
  (metal and streaks do not dominate). The output is resampled from the original, unclipped CT so
  electrode intensities are preserved.
- Initialization: the centroids of the top 110 mm of both head masks are aligned (CT and MRI cover
  different amounts of neck/face), then a coarse search over rotations and translations is followed
  by refinement of the 3 best candidate poses; the best one is refined at full resolution.
- Registration is done in world coordinates using the headers of both files, so any voxel
  orientation (RAS, LAS, oblique, ...) is handled.
- Registration runs on 2 mm copies of the images; the output is computed once, in memory, by
  resampling the original CT (linear interpolation) on the output grid. Typical runtime 1-2 min.

## Matlab
    ct2mrireg(ct_img, mr_img, out_img)            % output: MRI field of view, CT voxel size
    ct2mrireg(ct_img, mr_img, out_img, 0)         % output on the MRI grid
    ct2mrireg(ct_img, mr_img, out_img, 1, opts)   % options, see help ct2mrireg

Other options: `n_starts` (candidate poses refined, default 3), `search_delta` (rotation search step,
degrees, default 15; search range is +/-60), `nthreads`, `verbose`, `keep_workdir`.

Optional `opts.brain_mask`: a brain mask of `mr_img` (e.g. BrainSuite BSE). It is used only when its
volume is plausible (850-2000 cc), and only to restrict the MRI head mask to the brain dilated by
25 mm. It is not required, and it is not recommended unless the head mask contains large structures
unrelated to the CT.

See main_ct2mrireg.m for an example.

## Compiled Binary
    ct2mrireg.exe ct_img mr_img output_img

ct_img: the CT image in NIFTI format
mr_img: MR image in NIFTI format
output_img: output image in the NIFTI format

## Rebuilding MEX files
The Linux `.mexa64` files must not require an executable stack (recent glibc refuses to load such
files: "cannot enable executable stack"). Rebuild with `private/make_mex.m` if needed.
