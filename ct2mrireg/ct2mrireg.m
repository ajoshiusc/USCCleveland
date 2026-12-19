function out_img = ct2mrireg(ct_img, mr_img, out_img, hires, user_opts)
% CT2MRIREG  Rigid (6 dof) registration of a CT volume to a T1 MRI volume.
%
%   out_img = ct2mrireg(ct_img, mr_img, out_img)
%   out_img = ct2mrireg(ct_img, mr_img, out_img, hires)
%   out_img = ct2mrireg(ct_img, mr_img, out_img, hires, opts)
%
%   ct_img  : CT volume (.nii or .nii.gz), moving image
%   mr_img  : MRI volume (.nii or .nii.gz), reference image
%   out_img : output file name; the registered CT resampled on the MRI field of view
%   hires   : 1 (default) output on the MRI field of view at CT voxel size; 0 output on the MRI grid
%   opts    : optional struct with fields
%       .brain_mask    : brain mask file of mr_img (e.g. from BSE). Default '' (not used). Only used
%                        when its volume is plausible; it is then combined with the head mask, never
%                        used alone, because skull/scalp carry most of the CT-MRI information.
%       .nthreads      : number of threads (default: min(8, number of cores))
%       .n_starts      : number of initial poses refined in full (default 3)
%       .search_delta  : rotation search step in degrees (default 15)
%       .search_range  : rotation search range, +/- degrees (default 30)
%       .rot_scale, .rot_min : rotation step units of the optimizer (defaults 5 and 3 degrees)
%       .verbose       : default false
%
% Registration: normalized mutual information on head masks of CT (HU threshold) and MRI, with a
% coarse search over rotations and translations (after aligning the top of the head), followed by
% multi-scale refinement of the best few starting poses. No skull stripping is required.

if ~exist('hires', 'var') || isempty(hires)
   hires = 1;
end
if ischar(hires)
   hires = str2double(hires);
end
if ~exist('user_opts', 'var') || ~isstruct(user_opts)
   user_opts = struct();
end
def = struct('brain_mask', '', 'nthreads', min(8, feature('numcores')), 'n_starts', 3, 'search_delta', 15, 'search_range', 30, 'rot_scale', 5, 'rot_min', 3, 'verbose', false, ...
   'keep_workdir', '');
f = fieldnames(def);
for k = 1:numel(f)
   if ~isfield(user_opts, f{k}) || isempty(user_opts.(f{k}))
      user_opts.(f{k}) = def.(f{k});
   end
end

t_all = tic;
REG_VOX = 2.0; % mm, voxel size of the copies used for registration (final registration scale: 2 mm)

workdir = tempname();
mkdir(workdir);
if isempty(user_opts.keep_workdir)
   cleanupObj = onCleanup(@() rmdir_quiet(workdir));
else
   workdir = user_opts.keep_workdir; % debugging: keep intermediate files
   if ~exist(workdir, 'dir'), mkdir(workdir); end
end

% ---- MRI: reference, true header (registration is done in world coordinates) -------------
try
   [~, mr_ok] = check_nifti_file(mr_img, workdir);
   mr = load_untouch_nii_gz(mr_ok);
catch
   mr = bs_header(load_untouch_nii_gz(mr_img)); % unusable header: fall back to voxel grid
end
mr = first_volume(mr);
mr.hdr.dime.scl_slope = 0; mr.hdr.dime.scl_inter = 0;
mr_ref = fullfile(workdir, 'mri_ref.nii');          % full resolution: defines output grid
save_untouch_nii(mr, mr_ref);
mr_reg = fullfile(workdir, 'mri_reg.nii');          % ~1 mm copy used for registration
save_untouch_nii(downsample_nii(mr, REG_VOX), mr_reg);

fprintf('\nct2mrireg: MRI loaded (%.0f s)', toc(t_all));
% ---- CT: valid header, Hounsfield units ----------------------------------------------------
try
   [~, ct_ok] = check_nifti_file(ct_img, workdir);
   ct = load_untouch_nii_gz(ct_ok);
catch
   ct = bs_header(load_untouch_nii_gz(ct_img));
end
ct = first_volume(ct);
hu = ct_to_hu(ct);
% Output is resampled from the full resolution, unclipped CT (keeps electrode/metal intensities)
ct_out = ct;
if all(hu(:) == round(hu(:))) && max(abs(hu(:))) < 32767
   ct_out.img = int16(hu);
   ct_out.hdr.dime.datatype = 4; ct_out.hdr.dime.bitpix = 16;
else
   ct_out.img = single(hu);
   ct_out.hdr.dime.datatype = 16; ct_out.hdr.dime.bitpix = 32;
end
ct_out.hdr.dime.scl_slope = 0; ct_out.hdr.dime.scl_inter = 0;
out_res = double(ct.hdr.dime.pixdim(2:4));
ct_full = ct_out; % full resolution CT (HU) used to produce the output

% Registration copy: ~1 mm, metal/streaks clipped, plus head mask (tissue > -400 HU, no table)
ct_out.img = single(min(max(hu, -1024), 2000));
clear hu
ct_reg = downsample_nii(ct_out, REG_VOX);
clear ct_out ct
ct_file = fullfile(workdir, 'ct_reg.nii');
save_untouch_nii(ct_reg, ct_file);
ct_mask = ct_reg;
ct_mask.img = uint8(ct_head_mask(double(ct_reg.img), double(ct_reg.hdr.dime.pixdim(2:4))))*255;
ct_mask.hdr.dime.datatype = 2; ct_mask.hdr.dime.bitpix = 8;
ct_mask_file = fullfile(workdir, 'ct_mask.nii');
save_untouch_nii(ct_mask, ct_mask_file);
clear ct_reg ct_mask

fprintf('\nct2mrireg: CT loaded and prepared (%.0f s)', toc(t_all));
% ---- MRI head mask (no skull stripping needed) -------------------------------------------
mr_mask_file = fullfile(workdir, 'mri_mask.nii');
mm = load_untouch_nii_gz(mr_reg);
mm.img = uint8(mri_head_mask(double(mm.img), double(mm.hdr.dime.pixdim(2:4))))*255;
mm.hdr.dime.datatype = 2; mm.hdr.dime.bitpix = 8;
save_untouch_nii(mm, mr_mask_file);
clear mm
mr_mask_file = combine_with_brain_mask(mr_mask_file, user_opts.brain_mask, mr_reg, workdir);

% ---- Output grid: MRI field of view (CT voxel size if hires), MRI orientation ---------------
if hires ~= 0
   [out_B, out_sz, out_res] = make_grid(mr, out_res);
else
   out_B = [mr.hdr.hist.srow_x; mr.hdr.hist.srow_y; mr.hdr.hist.srow_z; 0 0 0 1];
   out_sz = double(mr.hdr.dime.dim(2:4)); out_res = double(mr.hdr.dime.pixdim(2:4));
end
out_hdr = mr.hdr;
clear mr

fprintf('\nct2mrireg: masks and output grid ready (%.0f s)', toc(t_all));
% ---- Registration -------------------------------------------------------------------------
opts = struct( ...
   'dof', 6, ...
   'similarity', 'mi', ...
   'pngout', false, ...
   'nthreads', user_opts.nthreads, ...
   'verbose', user_opts.verbose, ...
   'moving_mask', ct_mask_file, ...
   'static_mask', mr_mask_file, ...
   'BST_masks', false, ...
   'centroid_top_mm', 110, ...
   'reg_res', REG_VOX, ...
   'nbins', 64, 'parzen_width', 4, 'log_thresh', 1/(64*64*2), 'subsample', true, ...
   'write_output', false, 'centralgrad', false, 'rot_scale', user_opts.rot_scale, 'rot_min', user_opts.rot_min, ...
   'init_opts', struct('init_method', 'search', ...
                       'search_range', user_opts.search_range*[1 1 1], 'search_delta', user_opts.search_delta*[1 1 1], ...
                       'search_trans', {{0, [-15 0 15], [-20 -10 0 10 20]}}, ...
                       'search_imres', 8, 'n_starts', user_opts.n_starts), ...
   'scale_res', [8 4 REG_VOX], 'resize_scale', [0.4 0.6 1], 'max_iter', 100);

[M_world, ref_loc] = register_files_affine(ct_file, mr_reg, out_img, opts);
fprintf('ct2mrireg: registration done (%.0f s)', toc(t_all));

% ---- Output: full resolution CT resampled on the output grid (MRI field of view) ------------
write_output(ct_full, M_world, ref_loc, out_B, out_sz, out_res, out_hdr, out_img);
fprintf('\nct2mrireg: done (%.0f s)\n', toc(t_all));
end


% =============================================================================================
function nii = first_volume(nii)
if ndims(nii.img) > 3
   nii.img = nii.img(:,:,:,1);
   nii.hdr.dime.dim(1) = 3;
   nii.hdr.dime.dim(5) = 1;
end
end

function v = bs_header(v)
% Diagonal sform with original origin (BrainSuite convention); keeps voxel <-> mm mapping used by
% Brainstorm.
v.hdr.hist.srow_x(1:3) = [v.hdr.dime.pixdim(2), 0, 0];
v.hdr.hist.srow_y(1:3) = [0, v.hdr.dime.pixdim(3), 0];
v.hdr.hist.srow_z(1:3) = [0, 0, v.hdr.dime.pixdim(4)];
v.hdr.hist.sform_code = max(1, v.hdr.hist.sform_code);
v.hdr.dime.scl_slope = 0;
v.hdr.dime.scl_inter = 0;
end

function hu = ct_to_hu(ct)
% Apply scaling and bring intensities to Hounsfield units if they are stored with an offset.
hu = double(ct.img);
s = ct.hdr.dime.scl_slope; i0 = ct.hdr.dime.scl_inter;
if s ~= 0 && ~(s == 1 && i0 == 0)
   hu = hu*s + i0;
end
p = prctile(hu(1:7:end), [1 50 99.5]);
if p(1) >= -50 && p(3) > 1000
   % unsigned storage (air ~ 0): shift so that air is -1024
   hu = hu - 1024;
end
end

function m = mri_head_mask(v, res)
% Head mask of a T1 MRI: low threshold (fraction of Otsu level between background and tissue),
% largest connected component, closing and hole filling. Robust to noisy/bright background.
p = prctile(v(v > 0), [2 99.5]);
vn = min(max((v - p(1)) / max(p(2) - p(1), eps), 0), 1);
t = 0.5 * graythresh(vn(1:3:end));
m = vn > t;
r = max(1, round(4 ./ res(:)'));
m = imopen(m, ones(max(1, round(r/2))));
cc = bwconncomp(m, 26);
if cc.NumObjects > 1
   [~, i] = max(cellfun(@numel, cc.PixelIdxList));
   m = false(size(m));
   m(cc.PixelIdxList{i}) = true;
end
m = imclose(m, ones(2*r+1));
for k = 1:size(m, 3)
   m(:,:,k) = imfill(m(:,:,k), 'holes');
end
for k = 1:size(m, 1)
   m(k,:,:) = imfill(squeeze(m(k,:,:)), 'holes');
end
m = imfill(m, 'holes');
end

function m = ct_head_mask(hu, res)
% Head = tissue above -400 HU, largest connected component, holes filled. Removes table/air.
m = hu > -400;
r = max(1, round(2 ./ res(:)'));
m = imopen(m, ones(r));
cc = bwconncomp(m, 26);
if cc.NumObjects > 1
   [~, i] = max(cellfun(@numel, cc.PixelIdxList));
   m = false(size(m));
   m(cc.PixelIdxList{i}) = true;
end
m = imclose(m, ones(r*2+1));
for k = 1:size(m, 3)
   m(:,:,k) = imfill(m(:,:,k), 'holes');
end
m = imfill(m, 'holes');
end

function out = combine_with_brain_mask(head_mask_file, brain_mask_file, mr_reg_file, workdir)
% A brain mask (e.g. from BSE) is optional. It is used only when plausible, and only dilated so that
% skull and scalp remain in the cost (CT carries little contrast inside the brain).
out = head_mask_file;
if isempty(brain_mask_file) || ~exist(brain_mask_file, 'file')
   return;
end
bm = load_untouch_nii_gz(brain_mask_file);
vol = nnz(bm.img(:,:,:,1)) * prod(double(bm.hdr.dime.pixdim(2:4))) / 1000;
if vol < 850 || vol > 2000
   fprintf('\nIgnoring brain mask %s (implausible volume %.0f cc).\n', brain_mask_file, vol);
   return;
end
% brain mask onto the registration grid (world coordinates)
bm_reg = fullfile(workdir, 'brain_mask_reg.nii');
interp3_nii(brain_mask_file, mr_reg_file, bm_reg, 'nearest');
bm = load_untouch_nii_gz(bm_reg);
hm = load_untouch_nii_gz(head_mask_file);
r = max(1, round(25 ./ double(hm.hdr.dime.pixdim(2:4))));
[x, y, z] = ndgrid(-r(1):r(1), -r(2):r(2), -r(3):r(3));
se = (x/r(1)).^2 + (y/r(2)).^2 + (z/r(3)).^2 <= 1;
hm.img = uint8((hm.img > 0) & imdilate(bm.img(:,:,:,1) > 0, se))*255;
out = fullfile(workdir, 'mri_mask_brain25.nii');
save_untouch_nii_gz(hm, out);
end

function d = downsample_nii(nii, vox)
% Anti-aliased downsampling to ~vox mm (axes already coarser are kept); same field of view and
% world coordinates (voxel-corner box convention, as make_grid).
res_in = double(nii.hdr.dime.pixdim(2:4));
dim_in = double(nii.hdr.dime.dim(2:4));
sz = dim_in;
fine = res_in < 0.9*vox;
sz(fine) = max(1, round(dim_in(fine) .* res_in(fine) / vox));
d = nii;
if isequal(sz, dim_in)
   return;
end
d.img = imresize3(single(nii.img), sz, 'linear', 'Antialiasing', true);
res_out = dim_in .* res_in ./ sz;
A = [nii.hdr.hist.srow_x; nii.hdr.hist.srow_y; nii.hdr.hist.srow_z; 0 0 0 1];
S = [diag(res_out./res_in), (0.5*res_out./res_in - 0.5)'; 0 0 0 1];
B = A*S;
d.hdr.dime.dim(2:4) = sz;
d.hdr.dime.pixdim(2:4) = res_out;
d.hdr.dime.datatype = 16; d.hdr.dime.bitpix = 32;
d.hdr.dime.scl_slope = 0; d.hdr.dime.scl_inter = 0;
d.hdr.hist.srow_x = B(1,:); d.hdr.hist.srow_y = B(2,:); d.hdr.hist.srow_z = B(3,:);
d.hdr.hist.sform_code = max(1, d.hdr.hist.sform_code);
d.hdr.hist.qform_code = 0;
end

function [B, sz_out, res_out] = make_grid(mr, res_out)
% Same field of view as mr (voxel-corner box convention of resample_vol_res), voxel size res_out,
% header = MRI header scaled accordingly.
res_in = double(mr.hdr.dime.pixdim(2:4));
sz_out = max(1, round(double(mr.hdr.dime.dim(2:4)) .* res_in ./ res_out));
res_out = double(mr.hdr.dime.dim(2:4)) .* res_in ./ sz_out; % exact same box
A = [mr.hdr.hist.srow_x; mr.hdr.hist.srow_y; mr.hdr.hist.srow_z; 0 0 0 1];
% output voxel j (0-based) sits at input voxel ((j+0.5).*res_out./res_in - 0.5)
S = [diag(res_out./res_in), (0.5*res_out./res_in - 0.5)'; 0 0 0 1];
B = A*S;
end

function write_output(ct, M_world, ref_loc, B, sz, res, hdr, out_img)
% Resample the CT with the rigid transform onto the output grid, slice by slice (low memory).
% Same mapping as affine_transform_nii + interp3_nii: CT world is moved by inv(M_world) about ref_loc.
A_ct = double([ct.hdr.hist.srow_x; ct.hdr.hist.srow_y; ct.hdr.hist.srow_z; 0 0 0 1]);
S = eye(4); S(1:3,4) = -ref_loc(:);
Tnew = S \ (M_world \ (S*A_ct));         % transformed CT: voxel(0-based) -> world
V = Tnew \ B;                             % output voxel (0-based) -> CT voxel (0-based)
src = single(ct.img);
F = griddedInterpolant({1:size(src,1), 1:size(src,2), 1:size(src,3)}, src, 'linear', 'none');
clear src
[I, J] = ndgrid(0:sz(1)-1, 0:sz(2)-1);
out = zeros(sz, 'single');
for k = 0:sz(3)-1
   x = V(1,1)*I + V(1,2)*J + (V(1,3)*k + V(1,4)) + 1;
   y = V(2,1)*I + V(2,2)*J + (V(2,3)*k + V(2,4)) + 1;
   z = V(3,1)*I + V(3,2)*J + (V(3,3)*k + V(3,4)) + 1;
   out(:,:,k+1) = F(x, y, z);
end
out(isnan(out)) = 0; % outside the CT field of view (as in previous versions)
nii.hdr = hdr;
nii.untouch = 1;
nii.filetype = 2;
nii.ext = [];
nii.fileprefix = remove_extension(out_img);
nii.machine = 'ieee-le';
if isa(ct.img, 'int16')
   nii.img = int16(round(out));
   nii.hdr.dime.datatype = 4; nii.hdr.dime.bitpix = 16;
else
   nii.img = out;
   nii.hdr.dime.datatype = 16; nii.hdr.dime.bitpix = 32;
end
nii.hdr.dime.dim(1:5) = [3 sz 1];
nii.hdr.dime.pixdim(2:4) = res;
nii.hdr.dime.scl_slope = 0; nii.hdr.dime.scl_inter = 0;
nii.hdr.dime.cal_max = 0; nii.hdr.dime.cal_min = 0;
nii.hdr.dime.glmax = double(max(nii.img(:))); nii.hdr.dime.glmin = double(min(nii.img(:)));
nii.hdr.hist.srow_x = B(1,:); nii.hdr.hist.srow_y = B(2,:); nii.hdr.hist.srow_z = B(3,:);
nii.hdr.hist.sform_code = max(1, hdr.hist.sform_code);
nii.hdr.hist.qform_code = 0;
nii.hdr.hist.descrip = 'ct2mrireg';
save_untouch_nii_gz(nii, out_img);
end

function rmdir_quiet(d)
if exist(d, 'dir')
   try, rmdir(d, 's'); catch, end
end
end
