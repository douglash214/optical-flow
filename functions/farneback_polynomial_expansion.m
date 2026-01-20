function [A11, A12, A22, b1, b2] = farneback_polynomial_expansion(im, poly_n, poly_sigma)
%FARNEBACK_POLYNOMIAL_EXPANSION Compute polynomial expansion coefficients
%
% Approximates each local neighborhood with a quadratic polynomial:
%   f(x,y) = x^T * A * x + b^T * x + c
% where A is symmetric 2x2, b is 2x1, c is scalar.
%
% This implementation follows the OpenCV/Farneback approach using
% a 6x6 matrix inversion to properly compute the coefficients.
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

% Create coordinate arrays for kernel
x = (-poly_n:poly_n)';
n_pts = length(x);

% Build 1D Gaussian kernels (unnormalized first, then normalize)
g = exp(-x.^2 / (2 * poly_sigma^2));
g = g / sum(g);  % Normalize to sum to 1

xg = x .* g;     % x-weighted Gaussian
xxg = x.^2 .* g; % x^2-weighted Gaussian

% Build the 6x6 matrix G for polynomial fitting
% The polynomial basis is: [1, x, y, x^2, y^2, xy]
% We compute integrals of products of these with Gaussian weights
%
% The coefficients we want to find are: [c, b1, b2, A11, A22, A12]
% Note: In the polynomial x^T*A*x + b^T*x + c, the quadratic term expands to:
%   A11*x^2 + 2*A12*x*y + A22*y^2
% So the coefficient of x^2 is A11, coefficient of y^2 is A22, coefficient of xy is 2*A12

% Build 2D Gaussian for matrix construction
[xx, yy] = meshgrid(x, x);
G2d = exp(-(xx.^2 + yy.^2) / (2 * poly_sigma^2));

% Compute the moments needed for the matrix G
% G_ij = sum(basis_i * basis_j * gaussian_weight)
% Basis functions: b0=1, b1=x, b2=y, b3=x^2, b4=y^2, b5=xy

% These are products of 1D sums due to separability
s_1 = sum(g);          % sum of g (should be 1)
s_x = sum(xg);         % sum of x*g (should be ~0)
s_x2 = sum(xxg);       % sum of x^2*g
s_x3 = sum(x.^3 .* g); % sum of x^3*g (should be ~0)
s_x4 = sum(x.^4 .* g); % sum of x^4*g

% Build the 6x6 matrix G
% Ordering: [c, b1, b2, A11, A22, A12]
% But for solving, we use the OpenCV ordering which is different
%
% OpenCV computes:
%   r1 (or b1 in their code) corresponds to sum of f*g*g
%   r2 corresponds to sum of f*g*xg (x component)
%   r3 corresponds to sum of f*xg*g (y component)
%   r4 corresponds to sum of f*g*xxg (x^2 component)
%   r5 corresponds to sum of f*xxg*g (y^2 component)
%   r6 corresponds to sum of f*xg*xg (xy component)

% The equation to solve is:
% [r1]   [G00 G01 G02 G03 G04 G05] [c   ]
% [r2]   [G10 G11 G12 G13 G14 G15] [b1  ]
% [r3] = [G20 G21 G22 G23 G24 G25] [b2  ]
% [r4]   [G30 G31 G32 G33 G34 G35] [A11 ]
% [r5]   [G40 G41 G42 G43 G44 G45] [A22 ]
% [r6]   [G50 G51 G52 G53 G54 G55] [A12 ]

% Build G matrix using the fact that it's symmetric and separable
% G(i,j) = E[basis_i * basis_j] where E[] is expectation with Gaussian weight

G = zeros(6, 6);

% Row/col ordering: [1, x, y, x^2, y^2, xy]
% G(0,0) = E[1*1] = 1
G(1,1) = s_1 * s_1;

% G(0,1) = E[1*x] = E[x] = 0 (odd function)
G(1,2) = s_x * s_1;
G(2,1) = G(1,2);

% G(0,2) = E[1*y] = 0
G(1,3) = s_1 * s_x;
G(3,1) = G(1,3);

% G(0,3) = E[1*x^2] = E[x^2]
G(1,4) = s_x2 * s_1;
G(4,1) = G(1,4);

% G(0,4) = E[1*y^2] = E[y^2]
G(1,5) = s_1 * s_x2;
G(5,1) = G(1,5);

% G(0,5) = E[1*xy] = 0
G(1,6) = s_x * s_x;
G(6,1) = G(1,6);

% G(1,1) = E[x*x] = E[x^2]
G(2,2) = s_x2 * s_1;

% G(1,2) = E[x*y] = 0
G(2,3) = s_x * s_x;
G(3,2) = G(2,3);

% G(1,3) = E[x*x^2] = E[x^3] = 0
G(2,4) = s_x3 * s_1;
G(4,2) = G(2,4);

% G(1,4) = E[x*y^2] = E[x]*E[y^2] = 0
G(2,5) = s_x * s_x2;
G(5,2) = G(2,5);

% G(1,5) = E[x*xy] = E[x^2*y] = 0
G(2,6) = s_x2 * s_x;
G(6,2) = G(2,6);

% G(2,2) = E[y*y] = E[y^2]
G(3,3) = s_1 * s_x2;

% G(2,3) = E[y*x^2] = 0
G(3,4) = s_x2 * s_x;
G(4,3) = G(3,4);

% G(2,4) = E[y*y^2] = E[y^3] = 0
G(3,5) = s_1 * s_x3;
G(5,3) = G(3,5);

% G(2,5) = E[y*xy] = E[xy^2] = 0
G(3,6) = s_x * s_x2;
G(6,3) = G(3,6);

% G(3,3) = E[x^2*x^2] = E[x^4]
G(4,4) = s_x4 * s_1;

% G(3,4) = E[x^2*y^2] = E[x^2]*E[y^2]
G(4,5) = s_x2 * s_x2;
G(5,4) = G(4,5);

% G(3,5) = E[x^2*xy] = E[x^3*y] = 0
G(4,6) = s_x3 * s_x;
G(6,4) = G(4,6);

% G(4,4) = E[y^2*y^2] = E[y^4]
G(5,5) = s_1 * s_x4;

% G(4,5) = E[y^2*xy] = E[xy^3] = 0
G(5,6) = s_x * s_x3;
G(6,5) = G(5,6);

% G(5,5) = E[xy*xy] = E[x^2*y^2] = E[x^2]*E[y^2]
G(6,6) = s_x2 * s_x2;

% Invert the matrix
invG = inv(G);

% Extract the key inverse matrix elements we need
% For computing b1, b2: we need rows 2 and 3 of invG
% For computing A11, A22, A12: we need rows 4, 5, 6 of invG
%
% Actually, we only need certain elements because of the structure:
% - b1 only depends on r2 (due to symmetry, many terms are zero)
% - b2 only depends on r3
% - A11 depends on r1 and r4
% - A22 depends on r1 and r5
% - A12 depends on r6

% Compute the convolution responses
% r1 = sum of f * g(x) * g(y)
r1 = separable_filter(im, g, g);

% r2 = sum of f * xg(x) * g(y) -> captures df/dx
r2 = separable_filter(im, xg, g);

% r3 = sum of f * g(x) * xg(y) -> captures df/dy
r3 = separable_filter(im, g, xg);

% r4 = sum of f * xxg(x) * g(y) -> captures d^2f/dx^2
r4 = separable_filter(im, xxg, g);

% r5 = sum of f * g(x) * xxg(y) -> captures d^2f/dy^2
r5 = separable_filter(im, g, xxg);

% r6 = sum of f * xg(x) * xg(y) -> captures d^2f/dxdy
r6 = separable_filter(im, xg, xg);

% Now solve for the polynomial coefficients using invG
% The key insight from OpenCV is that due to the structure of G,
% only certain inverse matrix elements are needed:
%
% b1 = invG(2,2) * r2 (only depends on r2 because E[x*const]=E[x*y]=E[x*y^2]=E[x*xy]=0)
% b2 = invG(3,3) * r3 (symmetric case for y)
% A11 = invG(4,1)*r1 + invG(4,4)*r4 (depends on const and x^2 terms)
% A22 = invG(5,1)*r1 + invG(5,5)*r5 (depends on const and y^2 terms)
% A12 = invG(6,6) * r6 (only depends on xy term)

ig11 = invG(2,2);  % For b1
ig22 = invG(3,3);  % For b2
ig03 = invG(4,1);  % For A11 (const term contribution)
ig33 = invG(4,4);  % For A11 (x^2 term contribution)
ig04 = invG(5,1);  % For A22 (const term contribution)
ig44 = invG(5,5);  % For A22 (y^2 term contribution)
ig55 = invG(6,6);  % For A12

% Compute polynomial coefficients
b1 = ig11 * r2;  % df/dx
b2 = ig22 * r3;  % df/dy

A11 = ig03 * r1 + ig33 * r4;  % d^2f/dx^2 / 2
A22 = ig04 * r1 + ig44 * r5;  % d^2f/dy^2 / 2
A12 = ig55 * r6;              % d^2f/dxdy / 2

end

function out = separable_filter(im, kernel_row, kernel_col)
%SEPARABLE_FILTER Apply separable 2D filter using two 1D convolutions
%
% Applies kernel_row along rows (x direction) first,
% then kernel_col along columns (y direction).

% Ensure kernels are proper orientation
kernel_row = kernel_row(:)';  % Row vector for horizontal filtering
kernel_col = kernel_col(:);   % Column vector for vertical filtering

% Apply horizontal filter (along rows, x direction)
temp = imfilter(im, kernel_row, 'replicate', 'conv');

% Apply vertical filter (along columns, y direction)
out = imfilter(temp, kernel_col, 'replicate', 'conv');

end
