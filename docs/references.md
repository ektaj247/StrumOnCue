# References

## Robot piano playing

- [1] K. Zakka et al., "RoboPianist: Dexterous piano playing with deep reinforcement learning," CoRL 2023. https://arxiv.org/abs/2304.04150
- [2] C. Qian, J. Urain, K. Zakka, and J. Peters, "PianoMime: Learning a generalist, dexterous piano player from internet demonstrations," CoRL 2024. https://arxiv.org/abs/2407.18178
- [3] Y. Zhao et al., "RP1M: A large-scale motion dataset for piano playing with bi-manual dexterous robot hands," CoRL 2024. https://proceedings.mlr.press/v270/zhao25d.html
- [4] L. Chen et al., "Dexterous robotic piano playing at scale," 2025. https://arxiv.org/abs/2511.02504
- [5] W. Kim, W. Choi, and S. Im, "CANTABILE: Learning expressive dynamics for robotic piano performance," 2026. https://arxiv.org/abs/2609.18213
- [6] Y. Huang, R. Li, and Z. Tu, "PANDORA: Diffusion policy learning for dexterous robotic piano playing," 2025. https://arxiv.org/abs/2503.14545
- [7] A. Xie, H. Qi, and D. Sadigh, "HandelBot: Real-world piano playing via fast adaptation of dexterous robot policies," 2026. https://arxiv.org/abs/2603.12243

## Guitar playing

- [8] C. Luo, P. Tang, Y. Ma, and D. Huang, "Learning to play guitar with robotic hands," Computer Graphics Forum, vol. 43, no. 8, 2024. https://doi.org/10.1111/cgf.15166
- [9] P. Xu and R. Wang, "Synchronize dual hands for physics-based dexterous guitar playing," SIGGRAPH Asia 2024. https://doi.org/10.1145/3680528.3687692

## Rhythmic bimanual playing

- [10] H.-C. Fang, A. Xie, J. Grannen, K. Llontop, and D. Sadigh, "DexDrummer: In-hand, contact-rich, and long-horizon dexterous robot drumming," 2026. https://arxiv.org/abs/2603.22263

## Compositional generalization and instruction robustness

- [11] J. Gao, A. Xie, T. Xiao, C. Finn, and D. Sadigh, "Efficient data collection for robotic manipulation via compositional generalization," RSS 2024. https://doi.org/10.15607/RSS.2024.XX.013
- [18] S. Srikanth et al., "Red-teaming vision-language-action models via quality diversity prompt generation for robust robot policies," 2026. https://arxiv.org/abs/2603.12510

## Simulation and tooling

- [12] K. Zakka et al., "mjlab: A lightweight framework for GPU-accelerated robot learning," 2026. https://arxiv.org/abs/2601.22074
- [13] E. Todorov, T. Erez, and Y. Tassa, "MuJoCo: A physics engine for model-based control," IROS 2012. https://doi.org/10.1109/IROS.2012.6386109
- [14] Z. Liu et al., "Contact coverage-guided exploration for general-purpose dexterous manipulation," 2026. https://arxiv.org/abs/2603.10971

## RL algorithm and evaluation

- [15] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," 2017. https://arxiv.org/abs/1707.06347
- [17] R. Agarwal, M. Schwarzer, P. S. Castro, A. Courville, and M. G. Bellemare, "Deep reinforcement learning at the edge of the statistical precipice," NeurIPS 2021. https://arxiv.org/abs/2108.13264

## Datasets

- [16] S. Kantarelis et al., "CHORDONOMICON: A dataset of 666,000 songs and their chord progressions," 2024. https://arxiv.org/abs/2410.22046

## Added since the proposal (2026-11-21 to 2026-11-28)

Used for the human-like grip, barre chords, soft fingertips, the success rules, the RL ideas and the songs. What each gave the project, and whether it was read in full or from the abstract, is in [research/published-work.md](research/published-work.md), [research/chord-technique.md](research/chord-technique.md) and [research/ukulele-technique.md](research/ukulele-technique.md). Entries give only the details recorded there; where authors were not recorded, the identifier is given instead.

### Robot music and dexterous hands

- [19] "Biomimetic dexterous hand control for robotic piano playing using a two-stage RL curriculum," *Biomimetics*, 2026. Two-stage curriculum, fingering in the goal, chord weighting (RL ideas, final report section 7.7).
- [20] Posture regularization toward human-like hand poses for robot piano playing, arXiv 2606.23848, 2026.
- [21] "Exploiting passive behaviours for diverse musical playing using the parametric hand," *Frontiers in Robotics and AI*, 2024. Compliance and finger stiffness.
- [22] ARISTO Hand: a robot hand with active backward bending of the fingertip joint, arXiv 2605.30508, 2026. Evidence for the barre-chord conclusion.
- [23] PLATO Hand: fingertip with nail, bone and soft pad, arXiv 2602.05156, 2026. Basis for the soft fingertip pad.
- [24] Distributed compliance in robot fingertips, arXiv 2404.05262, 2024.
- [25] Soft-fingertip contact stiffness, PubMed Central PMC10526553, 2023.
- [26] H. Hajian and R. D. Howe, human fingertip mechanical impedance, *Journal of Biomechanical Engineering*, 1997. Human finger stiffness 0.3–3 N/mm (via [21]).

### Human hands, fingering and chord technique

- [27] C. E. Lang and M. H. Schieber, finger independence limited by passive coupling and neuromuscular control, *Journal of Neurophysiology*, 2004.
- [28] J. N. A. L. Leijnse et al., "The hand of the musician" (series), *Journal of Biomechanics*, 1992–1993.
- [29] W. B. Verwey, skilled chord playing as learned hand postures, *Experimental Brain Research*, 2023.
- [30] H. Heijink and R. G. J. Meulenbroek, guitarists' fingering under task constraints, *Journal of Motor Behavior*, 2002.
- [31] Bontempi et al., fingering as optimization, arXiv 2407.09052, 2024.
- [32] Radisavljevic and Driessen, guitar fingering learned from examples (path differences), 2004 (cited in [9]; not read).
- [33] Wortman and Smith, chord fingering by combinatorial search, 2021 (cited in [9]; not read).

### Teaching and community sources (not peer-reviewed; used as ideas to test)

- Live Ukulele, "Barre Chords on the Ukulele"; Ukulele Go, "Beating Ukulele Barre Chords" and "Changing Fingering for Faster Chord Changes"; Jeff Peterson, "How To Barre With Any Finger" (Ukulele Corner); Ukulele Magazine, alternate fingerings for chord changes; ukuleletricks.com, Bb chord; r/ukulele threads on D with big fingers and barre tips. Found 2026-11-21 to 2026-11-23.

### Song charts, strums and tempos

- Ultimate Guitar ukulele charts: Death Bed 3119621, Riptide 1391193 (and chords ver. 2, 1237247), Can't Help Falling in Love 1482967, Fly Me to the Moon 335196, Hey, Soul Sister 1443848, Stand By Me 73005 and 1724608, Viva la Vida 1383292.
- UkuTabs (Stand By Me about 118 BPM; Viva la Vida 138 BPM; Fly Me to the Moon about 120 BPM) and Hooktheory (Viva la Vida 138 BPM), checked 2026-11-23.
