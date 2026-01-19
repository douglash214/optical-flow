function rgb = flow_to_color(u, v, max_flow)
%FLOW_TO_COLOR Convert optical flow to color-coded visualization
%
% Uses the Middlebury color coding scheme where:
%   - Hue encodes flow direction (angle)
%   - Saturation encodes flow magnitude
%   - Value is constant (fully bright)
%
% This is the standard visualization used in optical flow benchmarks.
%
% Inputs:
%   u        - Horizontal flow component
%   v        - Vertical flow component
%   max_flow - (Optional) Maximum flow magnitude for normalization
%              If not provided, uses the max magnitude in the input
%
% Output:
%   rgb - Color-coded flow image (H x W x 3, double [0,1])
%
% Example:
%   [u, v] = farneback_flow(im1, im2);
%   rgb = flow_to_color(u, v);
%   imshow(rgb);
%
% See also: farneback_flow

[rows, cols] = size(u);

% Compute flow magnitude and angle
magnitude = sqrt(u.^2 + v.^2);
angle = atan2(-v, -u) / pi;  % Normalized to [-1, 1]

% Determine max flow for normalization
if nargin < 3 || isempty(max_flow)
    max_flow = max(magnitude(:));
end

% Handle case of zero flow
if max_flow == 0
    max_flow = 1;
end

% Normalize magnitude to [0, 1]
magnitude_norm = min(magnitude / max_flow, 1);

% Convert angle to hue [0, 1]
% Shift from [-1, 1] to [0, 1]
hue = (angle + 1) / 2;

% Build HSV image
% Hue = direction
% Saturation = magnitude
% Value = 1 (fully bright)
hsv_img = zeros(rows, cols, 3);
hsv_img(:,:,1) = hue;
hsv_img(:,:,2) = magnitude_norm;
hsv_img(:,:,3) = 1;

% Convert to RGB
rgb = hsv2rgb(hsv_img);

end
