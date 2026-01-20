function [du, dv] = farneback_displacement(A11_1, A12_1, A22_1, b1_1, b2_1, ...
                                          A11_2, A12_2, A22_2, b1_2, b2_2, ...
                                          u, v, winsize)
%FARNEBACK_DISPLACEMENT Compute displacement from polynomial coefficients
%
% Given polynomial approximations of two frames, computes the optical flow
% displacement by solving the system A * d = delta_b at each pixel.
%
% The A matrix and delta_b are smoothed over a local window to accumulate
% information and handle the aperture problem.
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
% See also: farneback_flow, farneback_polynomial_expansion

[rows, cols] = size(A11_1);

% Compute average A matrix from both frames
A11 = (A11_1 + A11_2) / 2;
A12 = (A12_1 + A12_2) / 2;
A22 = (A22_1 + A22_2) / 2;

% Compute delta_b = (b2 - b1) / 2
% The displacement d satisfies: A * d = delta_b
delta_b1 = (b1_2 - b1_1) / 2;
delta_b2 = (b2_2 - b2_1) / 2;

% Apply spatial smoothing to accumulate neighborhood information
% This makes the system more robust and handles the aperture problem
if winsize > 1
    % Create averaging kernel (box filter)
    avg_kernel = ones(winsize, winsize) / (winsize * winsize);

    % Smooth all matrix components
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

% Solve 2x2 system at each pixel: A * [du; dv] = delta_b
% Using explicit inverse formula for [a, b; b, c]:
%   inverse = (1/det) * [c, -b; -b, a] where det = a*c - b^2

% Compute determinant
det_A = A11_s .* A22_s - A12_s .* A12_s;

% Compute trace (sum of eigenvalues) for confidence measure
trace_A = A11_s + A22_s;

% For a 2x2 symmetric matrix:
%   eigenvalues = (trace ± sqrt(trace^2 - 4*det)) / 2
% The matrix is well-conditioned when both eigenvalues have same sign
% and sufficient magnitude.

% Compute the "minimum eigenvalue" magnitude as confidence measure
% For symmetric 2x2: min_eig = (trace - sqrt(trace^2 - 4*det)) / 2
discriminant = trace_A.^2 - 4 * det_A;
discriminant(discriminant < 0) = 0;  % Numerical protection
sqrt_disc = sqrt(discriminant);

% Eigenvalues (for symmetric matrix)
eig1 = (trace_A + sqrt_disc) / 2;
eig2 = (trace_A - sqrt_disc) / 2;

% The minimum absolute eigenvalue gives a measure of conditioning
min_abs_eig = min(abs(eig1), abs(eig2));

% Confidence: flow is reliable when the matrix has significant eigenvalues
% This is similar to the Harris corner detector's eigenvalue threshold
eigenvalue_threshold = 1e-6;
confidence = min_abs_eig ./ (min_abs_eig + eigenvalue_threshold);

% Regularize the determinant for inversion
% Add a small regularization proportional to the matrix magnitude
reg_scale = max(abs(trace_A(:))) * 1e-4;
if reg_scale == 0
    reg_scale = 1e-10;
end
det_reg = det_A + sign(det_A + 1e-10) .* reg_scale;

% Prevent very small determinants
det_reg(abs(det_reg) < reg_scale) = sign(det_reg(abs(det_reg) < reg_scale) + 0.5) .* reg_scale;

% Compute inverse determinant
inv_det = 1 ./ det_reg;

% Solve: d = A^(-1) * delta_b
% [du]   = 1/det * [ A22, -A12] * [db1]
% [dv]             [-A12,  A11]   [db2]
du_raw = inv_det .* (A22_s .* db1_s - A12_s .* db2_s);
dv_raw = inv_det .* (-A12_s .* db1_s + A11_s .* db2_s);

% Weight by confidence to suppress unreliable flow estimates
du = du_raw .* confidence;
dv = dv_raw .* confidence;

end
