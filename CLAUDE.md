# CLAUDE.md

This file provides guidance to Claude Code when working with this project.

## Project Overview

This is a MATLAB-based optical flow project for motion estimation and analysis in image sequences. Optical flow computes the apparent motion of objects between consecutive frames based on intensity patterns.

## Language & Environment

- **Primary Language**: MATLAB
- **File Extensions**: `.m` (scripts/functions), `.mat` (data files), `.mlx` (live scripts)
- **Toolboxes**: Computer Vision Toolbox, Image Processing Toolbox

## Code Style Guidelines

- Use descriptive variable names (avoid single letters except for loop indices)
- Add function headers with purpose, inputs, outputs, and example usage
- Use `%` for inline comments and `%%` for section breaks
- Prefer vectorized operations over loops when possible for performance
- End functions with `end` keyword for clarity

## Project Structure

```
/               - Main scripts
/functions      - Reusable MATLAB functions (flow estimation, visualization)
/data           - Input images, video sequences, ground truth flows
/output         - Generated flow fields, visualizations, results
```

## Common Commands

- Run script: Open in MATLAB and press F5 or type script name
- Run tests: `runtests('tests')`

## Optical Flow Notes

- Flow fields typically stored as 2-channel (u, v) velocity components
- Common algorithms: Horn-Schunck, Lucas-Kanade, Farneback
- Visualization often uses color-coded flow (hue=direction, saturation=magnitude)

## Notes

- Add project-specific conventions and documentation here as the project develops
