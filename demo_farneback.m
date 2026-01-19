%% Farneback Optical Flow Demo
% Demonstrates the Farneback optical flow algorithm with synthetic test images
% and visualizes the results.
%
% Run this script to test the implementation and see example outputs.

%% Setup
clear; clc; close all;

% Add functions to path
addpath('functions');

fprintf('===========================================\n');
fprintf('  Farneback Optical Flow Demo\n');
fprintf('===========================================\n\n');

%% Test 1: Simple Translation
fprintf('Test 1: Horizontal Translation\n');
fprintf('-------------------------------\n');

% Create a synthetic image with texture
[X, Y] = meshgrid(1:256, 1:256);
im1 = sin(X/10) .* cos(Y/10) + 0.5 * sin(X/5 + Y/5);
im1 = (im1 - min(im1(:))) / (max(im1(:)) - min(im1(:)));  % Normalize to [0,1]

% Create translated version (shift right by 5 pixels)
shift_x = 5;
shift_y = 0;
im2 = imtranslate(im1, [shift_x, shift_y], 'FillValues', 0);

% Compute optical flow
fprintf('Computing flow...\n');
tic;
[u, v] = farneback_flow(im1, im2);
elapsed = toc;
fprintf('Elapsed time: %.3f seconds\n', elapsed);

% Evaluate accuracy
mean_u = mean(u(:));
mean_v = mean(v(:));
fprintf('Expected flow: (%.1f, %.1f)\n', shift_x, shift_y);
fprintf('Mean computed flow: (%.2f, %.2f)\n', mean_u, mean_v);
fprintf('Error: (%.2f, %.2f)\n\n', abs(mean_u - shift_x), abs(mean_v - shift_y));

% Visualize
figure('Name', 'Test 1: Translation', 'Position', [100, 100, 1200, 400]);

subplot(1, 4, 1);
imshow(im1);
title('Frame 1');

subplot(1, 4, 2);
imshow(im2);
title('Frame 2 (shifted right)');

subplot(1, 4, 3);
rgb = flow_to_color(u, v);
imshow(rgb);
title('Flow (color coded)');

subplot(1, 4, 4);
% Quiver plot (subsample for visibility)
step = 16;
[Xq, Yq] = meshgrid(1:step:256, 1:step:256);
u_sub = u(1:step:end, 1:step:end);
v_sub = v(1:step:end, 1:step:end);
imshow(im1); hold on;
quiver(Xq, Yq, u_sub, v_sub, 0, 'r', 'LineWidth', 1.5);
title('Flow vectors');
hold off;

%% Test 2: Rotation
fprintf('Test 2: Rotation\n');
fprintf('----------------\n');

% Create circular pattern
[X, Y] = meshgrid(-127:128, -127:128);
R = sqrt(X.^2 + Y.^2);
theta = atan2(Y, X);
im1_rot = 0.5 + 0.5 * sin(R/8) .* cos(4*theta);
im1_rot = (im1_rot - min(im1_rot(:))) / (max(im1_rot(:)) - min(im1_rot(:)));

% Rotate by small angle
angle_deg = 3;
im2_rot = imrotate(im1_rot, angle_deg, 'bilinear', 'crop');

% Compute flow
fprintf('Computing flow...\n');
tic;
[u_rot, v_rot] = farneback_flow(im1_rot, im2_rot);
elapsed = toc;
fprintf('Elapsed time: %.3f seconds\n\n', elapsed);

% Visualize
figure('Name', 'Test 2: Rotation', 'Position', [100, 550, 1200, 400]);

subplot(1, 4, 1);
imshow(im1_rot);
title('Frame 1');

subplot(1, 4, 2);
imshow(im2_rot);
title(sprintf('Frame 2 (rotated %.0f°)', angle_deg));

subplot(1, 4, 3);
rgb_rot = flow_to_color(u_rot, v_rot);
imshow(rgb_rot);
title('Flow (color coded)');

subplot(1, 4, 4);
imshow(im1_rot); hold on;
quiver(Xq+128, Yq+128, u_rot(1:step:end, 1:step:end), v_rot(1:step:end, 1:step:end), 0, 'r', 'LineWidth', 1.5);
title('Flow vectors');
hold off;

%% Test 3: Divergent Flow (Zoom)
fprintf('Test 3: Divergent Flow (Zoom)\n');
fprintf('-----------------------------\n');

% Use the circular pattern
im1_zoom = im1_rot;

% Create zoomed version (center expansion)
scale = 1.05;
im2_zoom = imresize(im1_zoom, scale, 'bilinear');
% Crop to original size from center
[h, w] = size(im1_zoom);
[h2, w2] = size(im2_zoom);
crop_y = floor((h2 - h) / 2) + 1;
crop_x = floor((w2 - w) / 2) + 1;
im2_zoom = im2_zoom(crop_y:crop_y+h-1, crop_x:crop_x+w-1);

% Compute flow
fprintf('Computing flow...\n');
tic;
[u_zoom, v_zoom] = farneback_flow(im1_zoom, im2_zoom);
elapsed = toc;
fprintf('Elapsed time: %.3f seconds\n\n', elapsed);

% Visualize
figure('Name', 'Test 3: Divergent Flow', 'Position', [100, 1000, 1200, 400]);

subplot(1, 4, 1);
imshow(im1_zoom);
title('Frame 1');

subplot(1, 4, 2);
imshow(im2_zoom);
title('Frame 2 (zoomed 5%)');

subplot(1, 4, 3);
rgb_zoom = flow_to_color(u_zoom, v_zoom);
imshow(rgb_zoom);
title('Flow (color coded)');

subplot(1, 4, 4);
imshow(im1_zoom); hold on;
quiver(Xq+128, Yq+128, u_zoom(1:step:end, 1:step:end), v_zoom(1:step:end, 1:step:end), 0, 'r', 'LineWidth', 1.5);
title('Flow vectors');
hold off;

%% Color Wheel Legend
figure('Name', 'Flow Color Legend', 'Position', [1350, 100, 300, 350]);

% Create color wheel
[Xw, Yw] = meshgrid(-50:50, -50:50);
Rw = sqrt(Xw.^2 + Yw.^2);
u_wheel = Xw;
v_wheel = Yw;
u_wheel(Rw > 50) = 0;
v_wheel(Rw > 50) = 0;
rgb_wheel = flow_to_color(u_wheel, v_wheel, 50);

% Make background white
mask = Rw > 50;
for c = 1:3
    channel = rgb_wheel(:,:,c);
    channel(mask) = 1;
    rgb_wheel(:,:,c) = channel;
end

imshow(rgb_wheel);
title('Flow Color Legend');
xlabel('Horizontal motion');
ylabel('Vertical motion');

%% Summary
fprintf('===========================================\n');
fprintf('Demo complete!\n');
fprintf('===========================================\n');
fprintf('\nColor coding interpretation:\n');
fprintf('  - Hue (color) = flow direction\n');
fprintf('  - Saturation (intensity) = flow magnitude\n');
fprintf('  - Red = rightward, Cyan = leftward\n');
fprintf('  - Green = downward, Magenta = upward\n');
