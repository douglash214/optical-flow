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
% This represents the "motion" in the polynomial coefficients
delta_b1 = (b1_2 - b1_1) / 2;
delta_b2 = (b2_2 - b2_1) / 2;

% Adjust for current flow estimate (iterative refinement)
% When we have a current estimate (u,v), we're solving for the residual
% The adjustment accounts for the fact that f2 is evaluated at (x+u, y+v)
if ~isempty(u) && ~isempty(v) && any(u(:) ~= 0 | v(:) ~= 0)
    % Adjust b difference by A * [u; v]
    delta_b1 = delta_b1 - (A11 .* u + A12 .* v);
    delta_b2 = delta_b2 - (A12 .* u + A22 .* v);
end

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

% Add small regularization to avoid division by zero
epsilon = 1e-10;
det(abs(det) < epsilon) = epsilon;

% Compute inverse matrix elements
inv_det = 1 ./ det;

% Solve: d = -A^(-1) * delta_b
% [du]   = -1/det * [ A22, -A12] * [db1]
% [dv]             [-A12,  A11]   [db2]

du = -inv_det .* (A22_s .* db1_s - A12_s .* db2_s);
dv = -inv_det .* (-A12_s .* db1_s + A11_s .* db2_s);

% Handle degenerate cases where determinant is too small
% (indicates insufficient texture/gradient)
bad_mask = abs(det) < 1e-6;
du(bad_mask) = 0;
dv(bad_mask) = 0;

end
