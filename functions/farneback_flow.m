function [u, v] = farneback_flow(im1, im2, options)
%FARNEBACK_FLOW Compute dense optical flow using Farneback method
%
% Implements Gunnar Farneback's polynomial expansion-based optical flow
% algorithm with multi-scale pyramid processing for handling large motions.
%
% The algorithm approximates each image neighborhood with a quadratic
% polynomial and computes flow by analyzing how these polynomials transform
% between frames.
%
% This implementation is fully vectorized for optimal MATLAB performance.
%
% Inputs:
%   im1, im2  - Input images (grayscale or RGB, any numeric type)
%               Will be converted to grayscale double [0,1] internally
%   options   - (Optional) Struct with algorithm parameters:
%     .pyramid_scale  - Scale between pyramid levels (default: 0.5)
%     .num_levels     - Number of pyramid levels (default: 5)
%     .winsize        - Averaging window size (default: 15)
%     .num_iterations - Iterations per pyramid level (default: 3)
%     .poly_n         - Polynomial expansion neighborhood (default: 5)
%     .poly_sigma     - Gaussian sigma for polynomial (default: 1.1)
%
% Outputs:
%   u - Horizontal flow component (positive = rightward motion)
%   v - Vertical flow component (positive = downward motion)
%
% Example:
%   % Compute flow between two frames
%   [u, v] = farneback_flow(frame1, frame2);
%
%   % With custom parameters
%   opts.num_levels = 3;
%   opts.winsize = 21;
%   [u, v] = farneback_flow(frame1, frame2, opts);
%
% Reference:
%   Farneback, G. "Two-Frame Motion Estimation Based on Polynomial Expansion"
%   Scandinavian Conference on Image Analysis, 2003.
%
% See also: farneback_polynomial_expansion, farneback_displacement, flow_to_color

%% Parse options and set defaults
if nargin < 3
    options = struct();
end

% Default parameters (similar to OpenCV defaults)
pyramid_scale = get_option(options, 'pyramid_scale', 0.5);
num_levels = get_option(options, 'num_levels', 5);
winsize = get_option(options, 'winsize', 15);
num_iterations = get_option(options, 'num_iterations', 3);
poly_n = get_option(options, 'poly_n', 5);
poly_sigma = get_option(options, 'poly_sigma', 1.1);

%% Preprocess images
im1 = preprocess_image(im1);
im2 = preprocess_image(im2);

[rows, cols] = size(im1);

%% Build image pyramids
% Pyramids are stored from coarsest (index 1) to finest (index num_levels)
pyr1 = build_pyramid(im1, num_levels, pyramid_scale);
pyr2 = build_pyramid(im2, num_levels, pyramid_scale);

%% Coarse-to-fine flow estimation
% Initialize flow at coarsest level
[rows_c, cols_c] = size(pyr1{1});
u = zeros(rows_c, cols_c);
v = zeros(rows_c, cols_c);

% Process each pyramid level (coarse to fine)
for level = 1:num_levels
    im1_level = pyr1{level};
    im2_level = pyr2{level};
    [rows_l, cols_l] = size(im1_level);

    % Upsample flow from previous level (if not first level)
    if level > 1
        % Scale flow values by 1/pyramid_scale to account for resolution change
        u = imresize(u, [rows_l, cols_l], 'bilinear') / pyramid_scale;
        v = imresize(v, [rows_l, cols_l], 'bilinear') / pyramid_scale;
    end

    % Compute polynomial expansion for both images at this level
    [A11_1, A12_1, A22_1, b1_1, b2_1] = farneback_polynomial_expansion(im1_level, poly_n, poly_sigma);

    % Iterative refinement at this level
    for iter = 1:num_iterations
        % Warp second image by current flow estimate
        im2_warped = warp_image(im2_level, u, v);

        % Compute polynomial expansion of warped image
        [A11_2, A12_2, A22_2, b1_2, b2_2] = farneback_polynomial_expansion(im2_warped, poly_n, poly_sigma);

        % Compute displacement update
        [du, dv] = farneback_displacement(A11_1, A12_1, A22_1, b1_1, b2_1, ...
                                          A11_2, A12_2, A22_2, b1_2, b2_2, ...
                                          u, v, winsize);

        % Update flow
        u = u + du;
        v = v + dv;
    end
end

%% Ensure output is same size as input
if size(u, 1) ~= rows || size(u, 2) ~= cols
    u = imresize(u, [rows, cols], 'bilinear');
    v = imresize(v, [rows, cols], 'bilinear');
end

end

%% Helper Functions

function val = get_option(opts, field, default)
%GET_OPTION Get option value or default
if isfield(opts, field)
    val = opts.(field);
else
    val = default;
end
end

function im = preprocess_image(im)
%PREPROCESS_IMAGE Convert image to grayscale double [0,1]

% Convert to double
im = double(im);

% Convert RGB to grayscale if needed
if ndims(im) == 3
    im = 0.299 * im(:,:,1) + 0.587 * im(:,:,2) + 0.114 * im(:,:,3);
end

% Normalize to [0, 1]
if max(im(:)) > 1
    im = im / 255;
end
end

function pyramid = build_pyramid(im, num_levels, scale)
%BUILD_PYRAMID Build Gaussian pyramid from coarse to fine
%
% pyramid{1} = coarsest level
% pyramid{num_levels} = original image (finest level)

pyramid = cell(num_levels, 1);
pyramid{num_levels} = im;

% Build from fine to coarse
current = im;
for level = num_levels-1:-1:1
    % Smooth before downsampling to avoid aliasing
    sigma = 0.6 / scale;
    kernel_size = ceil(sigma * 3) * 2 + 1;
    gaussian_kernel = fspecial('gaussian', kernel_size, sigma);
    smoothed = imfilter(current, gaussian_kernel, 'replicate');

    % Downsample
    new_size = round([size(current, 1), size(current, 2)] * scale);
    current = imresize(smoothed, new_size, 'bilinear');
    pyramid{level} = current;
end
end

function warped = warp_image(im, u, v)
%WARP_IMAGE Warp image by flow field using bilinear interpolation
%
% Computes im2(x + u, y + v) for all pixels
% Fully vectorized using interp2

[rows, cols] = size(im);

% Create coordinate grids
[X, Y] = meshgrid(1:cols, 1:rows);

% Compute sampling coordinates
X_warp = X + u;
Y_warp = Y + v;

% Warp using bilinear interpolation
% Use 0 for out-of-bounds pixels
warped = interp2(im, X_warp, Y_warp, 'linear', 0);
end
