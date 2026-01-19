function [kernel, x_kernel] = farneback_gaussian_kernel(n, sigma)
%FARNEBACK_GAUSSIAN_KERNEL Generate Gaussian kernel and weighted coordinate kernel
%
% Generates a 1D Gaussian kernel and a coordinate-weighted Gaussian kernel
% for use in Farneback polynomial expansion.
%
% Inputs:
%   n     - Neighborhood size (kernel will be 2*n+1 in length)
%   sigma - Standard deviation of Gaussian
%
% Outputs:
%   kernel   - 1D Gaussian kernel (normalized)
%   x_kernel - Coordinate-weighted Gaussian (x * gaussian)
%
% Example:
%   [g, xg] = farneback_gaussian_kernel(5, 1.1);
%
% See also: farneback_polynomial_expansion, farneback_flow

% Create coordinate vector centered at zero
x = (-n:n)';

% Compute Gaussian weights
kernel = exp(-x.^2 / (2 * sigma^2));

% Normalize
kernel = kernel / sum(kernel);

% Coordinate-weighted kernel (not normalized - used for gradient computation)
x_kernel = x .* exp(-x.^2 / (2 * sigma^2));

end
