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
  <img src="https://img.shields.io/badge/Preprint-2026-blue" alt="Preprint" height="20">&nbsp;
  <a href="https://arxiv.org/abs/2612.36321"><img src="https://img.shields.io/badge/ArXiv-2612.36321-b31b1b?logo=arxiv&logoColor=red" alt="arXiv" height="20"></a>&nbsp;
  <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Coming%20Soon-blue" alt="Hugging Face" height="20">&nbsp;
  <a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/License-Apache%202.0-blue?logo=apache&logoColor=white" alt="License" height="20"></a>
</p>


## 💡 Key Idea: Why Sub-trajectory On-Policy Distillation (SOPD)?

Unified image restoration (UIR) models suffer from task interference across diverse degradations. Instead of adding extra modules (degradation prompt encoders, task routers, or MoE) that increase inference cost, we keep one plain, task-prompt-free model and alleviate task conflicts via post-training:

1. **Why On-Policy Distillation (OPD)?** — Standard off-policy distillation supervises noisy GT latents rather than the states the student actually visits at inference, while RL struggles to design pixel-faithful rewards. OPD lets task-specific teachers correct the student directly along its *own* denoising trajectories—alleviating task conflicts without architectural modifications.
2. **Why Sub-trajectory OPD (SOPD)?** — Full-trajectory OPD backpropagates through the entire denoising trajectory, incurring substantial training time and memory overhead. To address this, SOPD keeps the full no-grad rollout (staying strictly on-policy) but restricts gradient updates to a randomly sampled sub-trajectory window at each iteration——reducing optimization time by 7.9× while maintaining comparable restoration quality (27.55 vs. 27.59 dB PSNR).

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

## 📐 Method

<p align="center"><img src="assets/pipeline.png" width="100%" alt="SOPD framework overview"></p>

<p align="center"><sub><b>Figure 2.</b> The framework of <b>SOPD</b>: (a) full on-policy trajectory collection without gradient tracking, and (b) sub-trajectory on-policy distillation that aligns the task-prompt-free student and the frozen task-specific teacher in velocity space over a randomly sampled <i>w</i>-step window.</sub></p>

* **Task-Specific Teachers** — Rather than fine-tuning teachers with RL rewards (which can be bottlenecked by the base model's restoration fidelity), we initialize each teacher $T_{\phi_k}$ from `TF-UIR` and independently fine-tune it on a single degradation dataset $\mathcal{D}_k$ with an explicit task prompt $c_k$ via flow matching, avoiding multi-task interference.
* **Velocity-Space On-Policy Alignment** — Matching velocities ($\|v_t^{\text{stu}} - v_t^{\text{tea}}\|_2^2$) along the student's self-generated trajectory avoids the implicit timestep-dependent reweighting introduced by $\hat{x}_{t-1}$, $\hat{\epsilon}$, or $\hat{x}_0$ objectives, yielding the strongest restoration quality (`27.55 dB` vs. `26.95 / 26.68 / 27.21 dB`).
* **Two-Stage Sub-trajectory OPD (SOPD)** —
  * **Sampling**: Uniformly sample a window start $s \sim \mathcal{U}(\{1, \dots, T - w + 1\})$ (synchronized across ranks), run a full $T$-step no-grad rollout of the student in VAE latent space, and extract & detach (`stopgrad`) the $w$ consecutive states $\{x_s, \dots, x_{s+w-1}\}$.
  * **Optimization**: For each state in the $w$-step window, align the task-prompt-free student's velocity prediction with the frozen task-$k$ teacher, backpropagating and accumulating gradients step-by-step to update only the student's LoRA parameters.
* **Single-Step Restoration (`SOPD-UIR-s1`)** — Using Shortcut Models conditioned on step size $d$ (combining velocity supervision from the frozen multi-step `SOPD-UIR` with a self-consistency loss $\mathcal{L}_{\text{SC}}$), we distill `SOPD-UIR` into a 1-step restorer ($d = 1$ at inference) that preserves the gains of SOPD.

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
