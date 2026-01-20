function [A11, A12, A22, b1, b2] = farneback_polynomial_expansion(im, poly_n, poly_sigma)
%FARNEBACK_POLYNOMIAL_EXPANSION Compute polynomial expansion coefficients
%
% Approximates each local neighborhood with a quadratic polynomial:
%   f(x,y) = x^T * A * x + b^T * x + c
% where A is symmetric 2x2, b is 2x1, c is scalar.
%
% This implementation is fully vectorized using separable convolutions.
%
% Inputs:
%   im         - Input image (grayscale, double)
%   poly_n     - Polynomial neighborhood size (default: 5)
%   poly_sigma - Gaussian sigma for weighting (default: 1.1)
%
% Outputs:
%   A11, A12, A22 - Components of symmetric matrix A at each pixel
%   b1, b2        - Components of vector b at each pixel
%
% The polynomial model at each pixel is:
%   A = [A11, A12; A12, A22]  (symmetric)
%   b = [b1; b2]
%
% Example:
%   [A11, A12, A22, b1, b2] = farneback_polynomial_expansion(im, 5, 1.1);
%
% See also: farneback_flow, farneback_gaussian_kernel

% Default parameters
if nargin < 2 || isempty(poly_n)
    poly_n = 5;
end
if nargin < 3 || isempty(poly_sigma)
    poly_sigma = 1.1;
end

% Ensure double precision
im = double(im);
[rows, cols] = size(im);

% Generate basis kernels
[g, xg] = farneback_gaussian_kernel(poly_n, poly_sigma);

% Create all necessary 1D kernels for separable filtering
% g   = Gaussian
% xg  = x * Gaussian
% xxg = x^2 * Gaussian
x = (-poly_n:poly_n)';
xxg = (x.^2) .* exp(-x.^2 / (2 * poly_sigma^2));

% Normalize kernels appropriately
g_sum = sum(g);
xg_sum = sum(xg);  % Should be ~0
xxg_sum = sum(xxg);

% Compute weighted sums using separable convolutions
% These form the basis for solving the polynomial coefficients

% r1 = sum of image weighted by Gaussian
r1 = separable_filter(im, g, g);

% r2 = sum of x * image weighted by Gaussian
r2 = separable_filter(im, g, xg);

% r3 = sum of y * image weighted by Gaussian
r3 = separable_filter(im, xg, g);

% r4 = sum of x^2 * image weighted by Gaussian
r4 = separable_filter(im, g, xxg);

% r5 = sum of y^2 * image weighted by Gaussian
r5 = separable_filter(im, xxg, g);

% r6 = sum of x*y * image weighted by Gaussian
r6 = separable_filter(im, xg, xg);

% Compute normalization factors (sums of basis functions squared, weighted by Gaussian)
% These are constants for a given kernel size

% sum(g)
s_g = sum(g);

% sum(x^2 * g) - for computing b coefficients
s_xxg = sum(x.^2 .* exp(-x.^2 / (2 * poly_sigma^2)));

% sum(x^4 * g) - for computing A coefficients
s_x4g = sum(x.^4 .* exp(-x.^2 / (2 * poly_sigma^2)));

% Solve for polynomial coefficients using weighted least squares
% The system is set up to minimize sum of w(x,y) * (f - polynomial)^2

% For the quadratic terms (A matrix):
% Using the orthogonality of polynomial basis with Gaussian weights
% A11 corresponds to coefficient of x^2/2
% A22 corresponds to coefficient of y^2/2
% A12 corresponds to coefficient of xy

% Normalization for quadratic terms
norm_xx = s_g * s_x4g;
norm_xy = s_xxg * s_xxg;

% Compute A matrix components
% A11 = (1/2) * coefficient of x^2 term
% We use: integral(x^2 * f * g) = A11 * integral(x^4 * g) + c * integral(x^2 * g)
% After some algebra, considering orthogonality:

% For properly normalized polynomial expansion, we use a simplified approach
% based on Farneback's original formulation

% Compute moments
M00 = separable_filter(ones(rows, cols), g, g);  % Sum of weights

% Normalize by total weight
r1 = r1 ./ M00;  % Weighted mean
r2 = r2 ./ M00;
r3 = r3 ./ M00;
r4 = r4 ./ M00;
r5 = r5 ./ M00;
r6 = r6 ./ M00;

% Compute variance terms for normalization
var_x = s_xxg / s_g;  % E[x^2]
var_x2 = s_x4g / s_g;  % E[x^4]

% The polynomial coefficients are obtained by solving:
% For b (linear terms): b = gradient of f at center
% For A (quadratic terms): A = Hessian/2 of f at center

% Linear coefficients (gradient approximation)
% b1 = df/dx, b2 = df/dy
% r3 captures X-gradient (xg applied along rows), r2 captures Y-gradient (xg applied along columns)
% The sign is negated because convolution with antisymmetric kernel gives opposite sign
b1 = -r3 / var_x;  % df/dx from r3
b2 = -r2 / var_x;  % df/dy from r2

% Quadratic coefficients
% A11 = (1/2) * d^2f/dx^2
% A22 = (1/2) * d^2f/dy^2
% A12 = (1/2) * d^2f/dxdy

% Second derivative approximation
% d^2f/dx^2 ~ (f(x+1) - 2*f(x) + f(x-1))
% In terms of moments: related to r4 - r1

% Compute the quadratic terms
% Using the relation: x^2 * f integrated gives us info about curvature
% r5 captures X^2 weighted sum (xxg applied along rows), r4 captures Y^2 weighted sum
A11 = (r5 - r1 * var_x) / (var_x2 - var_x^2);  % d²f/dx² from r5
A22 = (r4 - r1 * var_x) / (var_x2 - var_x^2);  % d²f/dy² from r4
A12 = r6 / (var_x^2);

% Scale factors to match Farneback's formulation
% The factor of 0.5 converts Hessian to the A matrix in x^T*A*x form
A11 = A11 / 2;
A22 = A22 / 2;
A12 = A12 / 2;

end

function out = separable_filter(im, kernel_row, kernel_col)
%SEPARABLE_FILTER Apply separable 2D filter using two 1D convolutions
%
% Applies kernel_col along columns first, then kernel_row along rows.
% This is faster than a full 2D convolution.

% Ensure kernels are column vectors for consistent behavior
kernel_row = kernel_row(:)';  % Row vector for horizontal filtering
kernel_col = kernel_col(:);   % Column vector for vertical filtering

% Apply vertical filter (along columns)
temp = imfilter(im, kernel_col, 'replicate', 'conv');

% Apply horizontal filter (along rows)
out = imfilter(temp, kernel_row, 'replicate', 'conv');

end
