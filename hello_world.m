%% Hello World - Optical Flow Project
% A simple introductory script for the optical flow project
%
% This script demonstrates basic MATLAB functionality and verifies
% the environment is set up correctly.

%% Display welcome message
disp('Hello World!');
disp('Welcome to the Optical Flow Project');
disp('-----------------------------------');

%% Check for required toolboxes
fprintf('\nChecking toolbox availability:\n');

% Check Computer Vision Toolbox
if license('test', 'Video_and_Image_Blockset')
    disp('  [OK] Computer Vision Toolbox is available');
else
    disp('  [--] Computer Vision Toolbox not found');
end

% Check Image Processing Toolbox
if license('test', 'Image_Toolbox')
    disp('  [OK] Image Processing Toolbox is available');
else
    disp('  [--] Image Processing Toolbox not found');
end

%% Display MATLAB version info
fprintf('\nMATLAB Version: %s\n', version);

disp('-----------------------------------');
disp('Setup complete. Ready for optical flow analysis!');
