<h1 align="center">SOPD-UIR: Generative Unified Image Restoration via Sub-trajectory On-Policy Distillation</h1>

<p align="center">
  <a href="https://scholar.google.com/citations?user=y5bqy0AAAAAJ&hl=en"><b>Qiaosi Yi</b></a><sup>1,2</sup> &nbsp;|&nbsp;
  <a href="https://scholar.google.com/citations?user=UX26wSMAAAAJ&hl=en"><b>Zhengqiang Zhang</b></a><sup>1,2</sup> &nbsp;|&nbsp;
  <a href="https://scholar.google.com/citations?user=wzdCc-QAAAAJ&hl=en"><b>Shuaizheng Liu</b></a><sup>1,2</sup> &nbsp;|&nbsp;
  <a href="https://scholar.google.com/citations?user=deOgt-MAAAAJ&hl=zh-CN"><b>Chenxi Xie</b></a><sup>1,2</sup> &nbsp;|&nbsp;
  <a href="https://scholar.google.com/citations?user=ZCDjTn8AAAAJ&hl=en"><b>Lingchen Sun</b></a><sup>1,2</sup> &nbsp;|&nbsp;
  <a href="https://scholar.google.com/citations?user=Qt4WlSkAAAAJ&hl=en"><b>Yuhui Wu</b></a><sup>1,2</sup> &nbsp;|&nbsp;
  <a href="https://scholar.google.com/citations?user=0Z89rfUAAAAJ&hl=en"><b>Jixin Zhao</b></a><sup>1,2</sup> &nbsp;|&nbsp;
  <a href="https://scholar.google.com/citations?user=tAK5l1IAAAAJ&hl=en"><b>Lei Zhang</b></a><sup>1,2</sup>
</p>

<p align="center"><sup>1</sup> The Hong Kong Polytechnic University, <sup>2</sup> OPPO Research Institute

<p align="center">
  <img src="https://img.shields.io/badge/Preprint-2026-blue.svg" alt="Preprint" height="20">
  <img src="https://img.shields.io/badge/arXiv-Coming%20Soon-b31b1b.svg" alt="arXiv" height="20">
  <a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License" height="20"></a>
</p>

---


## 💡 Key Idea: Why Sub-trajectory On-Policy Distillation (SOPD)?

Unified image restoration (UIR) models suffer from **task interference** across heterogeneous degradations. Existing T2I-based approaches mitigate this by modifying the architecture (e.g., degradation prompt encoders, task routers, or MoE), adding extra parameters and inference overhead. **On-policy distillation (OPD)** offers an architecture-free post-training alternative—guiding a single task-prompt-free model along its *own* denoising trajectories using specialized task teachers.

However, directly applying full-trajectory OPD to UIR faces two core bottlenecks that motivate **SOPD**:

1. **Full-trajectory OPD is prohibitively expensive** — Backpropagating through every denoising step ($T = 40$) dominates training time and memory. **SOPD** keeps the **complete no-grad on-policy rollout** (so intermediate states stay strictly on-policy without distribution drift), but restricts gradient updates to a **randomly sampled $w$-step window** ($w = 5$) at each iteration. Over training, random windows cover the entire trajectory—cutting optimization cost by **7.9×** (total **3.5×**) while matching full-trajectory OPD (`27.55` vs. `27.59 dB` PSNR).
2. **RL teachers and transition losses fall short for faithful restoration** — Unlike T2I generation, UIR demands pixel-level fidelity where RL-tuned teachers struggle to improve over the base model, and transition/noise/clean-image losses introduce timestep-dependent reweighting. We instead pair independently fine-tuned **task-specific supervised teachers** with **velocity-space alignment**, enabling a single task-prompt-free student to approach task-specific teacher quality—and retain these gains even after **single-step distillation (`SOPD-UIR-s1`)**.

```python
# --- Sampling (no gradient) ---
s = randint(1, T - w + 1)                                   # uniform window start (synced across ranks)
z_lq = vae.encode(y)                                        # LQ latent for sample (y, k, c_k)
with torch.no_grad():
    traj = rollout(student, z_lq, steps=T)                  # full on-policy rollout {x_0, ..., x_T}
window = [traj[j].detach() for j in range(s, s + w)]        # extract & stopgrad w consecutive states

# --- Optimization (gradients restricted to the w-step window) ---
for j, x_j in zip(range(s, s + w), window):
    with torch.no_grad():
        v_tea = teacher_k(x_j, z_lq, timesteps[j], c_k)     # frozen task-k teacher (w/ task prompt c_k)
    v_stu = student(x_j, z_lq, timesteps[j])                # task-prompt-free student
    mse(v_stu, v_tea).backward()                            # backprop & accumulate student LoRA gradients
optimizer.step()                                            # update student LoRA parameters
```


---

## 📅 Release Plan

- [ ] Release inference and evaluation scripts
- [ ] Release pre-trained checkpoints (`TF-UIR`, `SOPD-UIR`, `SOPD-UIR-s1`)
- [ ] Release SOPD post-training and single-step distillation code

---

## 📝 Citation

If you find this work helpful, please consider citing:

```bibtex
@article{yi2026sopduir,
  title   = {SOPD-UIR: Generative Unified Image Restoration via Sub-trajectory On-Policy Distillation},
  author  = {Yi, Qiaosi and Zhang, Zhengqiang and Liu, Shuaizheng and Xie, Chenxi and
             Sun, Lingchen and Wu, Yuhui and Zhao, Jixin and Zhang, Lei},
  journal = {arXiv preprint arXiv:2612.xxxxx},
  year    = {2026}
}
```

---

## ⚖️ License

Released under the **Apache License 2.0** — the `LICENSE` file will be included together with the code release. Datasets and backbone models used in this work retain their own licenses; please follow them when reproducing the results above.
