# GIF Visualizations for Diffusion & Flow Models

Animated visualizations explaining core concepts in diffusion models, flow matching, and image editing.

## Diffusion Models

![Diffusion Models](diffusion_models_conceptual.gif)

## Flow Matching

![Flow Matching](flow_matching_conceptual.gif)

## Rectified Flow

![Rectified Flow](rectified_flow_conceptual.gif)

## Piecewise Integral Approximation

| Linear | General |
|--------|---------|
| ![Linear](integral/piecewise_integral_approximation_linear.gif) | ![General](integral/piecewise_integral_approximation.gif) |

## Gaussian Noise Process

| Tiger (Forward) | Cat (Forward) |
|-----------------|---------------|
| ![Tiger](tiger_cat/tiger_gaussian_noise.gif) | ![Cat](tiger_cat/cat_gaussian_noise.gif) |

## ODE Inversion & FlowEdit

| ODE Inversion | FlowEdit |
|---------------|----------|
| ![ODE Inv](ode_inv/ode_inv.gif) | ![FlowEdit](ode_inv/flowedit.gif) |

## Pyramid Edit

![Pyramid Edit](pyramid_edit/pyramid_edit.gif)

## DNAEdit

### Perfect Reconstruction (Image -> Noise -> Image)

![Perfect Reconstruction](DNAEdit/rec_perfect.gif)

### Reconstruction Shift (Accumulated Drift Error)

![Reconstruction Shift](DNAEdit/rec_shift.gif)

### Editing with Target Prompt Guidance

![Editing](DNAEdit/rec_edit.gif)

## References

If you find these visualizations helpful, please consider citing the related papers:

- **FIVE-Bench** (ICCV 2025) - A fine-grained video editing benchmark for evaluating emerging diffusion and rectified flow models
- **DNAEdit** (NeurIPS 2025 Spotlight) - Direct Noise Alignment for text-guided rectified flow editing
- **SplitFlow** (NeurIPS 2025) - Flow decomposition for inversion-free text-to-image editing

```bibtex
@inproceedings{li2025five,
  title={Five-bench: A fine-grained video editing benchmark for evaluating emerging diffusion and rectified flow models},
  author={Li, Minghan and Xie, Chenxi and Wu, Yichen and Zhang, Lei and Wang, Mengyu},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={16672--16681},
  year={2025}
}

@article{xie2025dnaedit,
  title={DNAEdit: Direct Noise Alignment for Text-Guided Rectified Flow Editing},
  author={Xie, Chenxi and Li, Minghan and Li, Shuai and Wu, Yuhui and Yi, Qiaosi and Zhang, Lei},
  journal={NeurIPS 2025 (Spotlight)},
  year={2025}
}

@article{yoon2025splitflow,
  title={SplitFlow: Flow Decomposition for Inversion-Free Text-to-Image Editing},
  author={Yoon, Sung-Hoon and Li, Minghan and Beaudouin, Gaspard and Wen, Congcong and Azhar, Muhammad Rafay and Wang, Mengyu},
  journal={NeurIPS 2025},
  year={2025}
}
```