function [du, dv] = farneback_displacement(A11_1, A12_1, A22_1, b1_1, b2_1, ...
                                           A11_2, A12_2, A22_2, b1_2, b2_2, ...
                                           u, v, winsize)
%FARNEBACK_DISPLACEMENT Compute displacement from polynomial coefficients
%
% Given polynomial approximations of two frames, computes the optical flow
% displacement that minimizes the difference between the polynomials.
%
% The displacement (du, dv) satisfies:
%   A * d = delta_b
% where A is the average of the two A matrices and delta_b is the
% difference in b vectors, adjusted for the current flow estimate.
%
% This implementation is fully vectorized - no loops over pixels.
%
% Inputs:
%   A11_1, A12_1, A22_1, b1_1, b2_1 - Polynomial coefficients from frame 1
%   A11_2, A12_2, A22_2, b1_2, b2_2 - Polynomial coefficients from frame 2
%   u, v      - Current flow estimate (for iterative refinement)
%   winsize   - Averaging window size for smoothing
%
% Outputs:
%   du, dv - Displacement update (flow = u + du, v + dv)
%
% Example:
%   [du, dv] = farneback_displacement(A11_1, A12_1, A22_1, b1_1, b2_1, ...
%                                     A11_2, A12_2, A22_2, b1_2, b2_2, ...
%                                     u, v, 15);
%
% See also: farneback_flow, farneback_polynomial_expansion

[rows, cols] = size(A11_1);

% Compute average A matrix from both frames
% A_avg = (A1 + A2) / 2
A11 = (A11_1 + A11_2) / 2;
A12 = (A12_1 + A12_2) / 2;
A22 = (A22_1 + A22_2) / 2;

% Compute delta_b = (b2 - b1) / 2
% When f2(x) ≈ f1(x - d), meaning frame2 is frame1 shifted by d,
% the displacement d satisfies: d = (1/2) * A^(-1) * (b2 - b1)
% This gives positive d when frame2 content has moved in positive direction
delta_b1 = (b1_2 - b1_1) / 2;
delta_b2 = (b2_2 - b2_1) / 2;

% Note: When using iterative refinement with warping, the polynomial
% expansion is computed on the warped image, so the b coefficients
% already reflect the residual. No additional adjustment is needed here.

% Build the components for the system A*d = -delta_b
% We need to solve [A11, A12; A12, A22] * [du; dv] = -[delta_b1; delta_b2]
% at every pixel

% Apply spatial smoothing to accumulate neighborhood information
% This makes the system more robust and handles the aperture problem
if winsize > 1
    % Create averaging kernel
    avg_kernel = ones(winsize, winsize) / (winsize * winsize);

    % Smooth all matrix components (vectorized)
    A11_s = imfilter(A11, avg_kernel, 'replicate');
    A12_s = imfilter(A12, avg_kernel, 'replicate');
    A22_s = imfilter(A22, avg_kernel, 'replicate');
    db1_s = imfilter(delta_b1, avg_kernel, 'replicate');
    db2_s = imfilter(delta_b2, avg_kernel, 'replicate');
else
    A11_s = A11;
    A12_s = A12;
    A22_s = A22;
    db1_s = delta_b1;
    db2_s = delta_b2;
end

% Solve 2x2 system at each pixel using explicit inverse formula
% For [a, b; b, c], inverse is (1/det) * [c, -b; -b, a]
% where det = a*c - b^2

% Compute determinant
det = A11_s .* A22_s - A12_s .* A12_s;

% Handle near-singular cases by clamping very small determinants
% Use absolute threshold - if determinant is smaller than this,
% the matrix is essentially singular
min_det = 1e-10;
det(abs(det) < min_det) = sign(det(abs(det) < min_det) + 0.5) .* min_det;  % Preserve sign, clamp magnitude

% Compute inverse
inv_det = 1 ./ det;

% Solve: d = A^(-1) * delta_b
% [du]   = 1/det * [ A22, -A12] * [db1]
% [dv]             [-A12,  A11]   [db2]
du = inv_det .* (A22_s .* db1_s - A12_s .* db2_s);
dv = inv_det .* (-A12_s .* db1_s + A11_s .* db2_s);

end
