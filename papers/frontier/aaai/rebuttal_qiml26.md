# Rebuttal — QIML 2026 Submission 0431

**Title**: The Pauli Lightcone Frontier as a Space-Time Observable for Quantum Noise Characterization
**Author**: Paolo D'Alberto, Advanced Micro Devices, Inc.

---

## Response to Reviewer 1 — Weak Reject

We thank Reviewer 1 for acknowledging the novelty of the contribution and for the
specific, actionable feedback. All four technical points have been addressed in the revision.

**(1) χ saturation.**
The choice of χ=50 for rect 7×7 reflects practical constraints of memory, wall-clock time,
and accuracy studied in detail in our companion paper (arXiv:2606.30985). The wavemap
observables (l_γ(v), r_γ(v), L_γ(v)) are computed at the leading edge of the lightcone
where bond dimension is smallest by construction. The threshold ε_th defines the precision
with which we observe the wavefront's presence and amplitude ratio — the frontier observables
are therefore least sensitive to interior truncation error.

We also have additional experimental data documenting failure modes of the methodology —
in particular, the heavy-hex 20-cycle case where boundary reflection empties the frontier
and α(t) becomes ill-conditioned (visible in Table 3, cycles 12--15). More dramatic exceptions
were also found, including catastrophic simulation failures (singular values exceeding 1)
that produce unphysical states; these are documented and annotated in the code but are
attributable to simulation dynamics rather than lightcone physics, and were therefore omitted
from this paper. The full experimental record will be shared in the extended version.

**(2) ε_th not specified.**
Added explicitly (ε_th = 10^{-4}) at first use in §3 and in all relevant captions. We note
that this value is the same as the eigenvalue zeroing threshold used in the simulation's QR
truncation — a deliberate choice that connects the observational tolerance to the simulation's
numerical precision.

**(3) L(t) undefined.**
Defined at first use as L(t) = Σ_v -ln(n_MPF/n_nl), the global cross-entropy loss summed
over active sites at cycle t, in the text, table caption, and figure caption.

**(4) Figure placement.**
The full-width figure was included purely as a graphical representation of the results for
the review process. It has been rescaled and annotated with explicit Row 1/2/3/4 labels.

This paper is a research proposal — a first attempt to make the space-time structure of
operator spreading observable, site by site and cycle by cycle. The revision addresses all
specific concerns raised and we ask the editor to consider it for the discussion paper category.

---

## Response to Reviewer 2 — Reject

We thank Reviewer 2 for the time spent reviewing the submission and for the editorial observations.

However, we respectfully note that a score of -2 (Reject) should reflect a scientific
assessment of the paper's contribution, novelty, and correctness. The review raises no
scientific objection. It does not address the paper's central topic — the non-identity
Pauli weight n(v,t) as a site-resolved space-time observable for quantum noise
characterization — nor does it challenge the novelty of the wavemap, the cross-entropy
objective, or the α(t) recovery results. Reviewer 1, by contrast, explicitly acknowledged
that "the idea of replacing the autocorrelation with n_γ(v,t) is novel."

By our understanding of the field, the paper presents a novel contribution at the
intersection of classical GPU simulation, quantum physics, and information theory —
precisely the audience this symposium was designed to engage. The wavemap observable
and the α(t) recovery method open a discussion about how classical simulation can
characterize and mitigate quantum noise in a spatially resolved, model-free way, with
a direct path to hardware validation via zero-noise extrapolation. This is, we believe,
exactly the kind of proposal that benefits from symposium discussion rather than journal
precision.

The review provides valuable editorial notes that we have addressed in the revision.
However, it does not engage with the topic itself, its fitness to the symposium scope,
or the scientific novelty of the contribution. A rejection on purely editorial grounds —
without any assessment of whether the work belongs in this forum — does not give the
editor sufficient basis to exclude it from discussion. We respectfully ask the editor
to consider whether the revised paper merits inclusion as a discussion paper, where the
community can engage directly with the ideas.

We address each editorial point in turn:

**(1) Figure placement and subplot captions.**
We apologize for the figure format. The full-width figure was intended as graphical
support to highlight the spatial nature of the contribution — the four-row layout maps
directly to the four stages of the analysis. All data shown in the figure is available
in tabular form (Tables 1--5); in a 4-page format the figure could be removed without
loss of scientific content. The revision adds explicit Row 1/2/3/4 labels to the caption.

**(2) Clarity of presentation.**
We have made our utmost effort to convey the information clearly, through several rounds
of revision among the authors. The revision adds explicit definitions for all quantities
at first use (ε_th, L(t), L_γ(v)) and we welcome specific suggestions on any passage
that remains unclear.

**(3) AAAI format.**
We followed the AAAI author kit to the best of our ability. The figure appearing after
the references is standard LaTeX behavior for full-width figure* floats in two-column
format, not a deviation from the style guidelines.

**(4) Statistical analysis and reproducibility.**
We agree there are limitations. The simulation provides an interpretation of the physics
through the probability associated with Pauli weights — the same foundation as overlap
and inner product methods. The cross-entropy minimization is grounded in information
theory: minimizing KL divergence between the noisy and noiseless probability distributions
is the natural objective when the quantities being compared are probabilities (Jaynes 1957).
We have explored other probability distance measures and the cross-entropy is the most
principled choice for this setting; a comparative study of statistical divergence measures
is available in the literature (arXiv:1205.1880). If the reviewer's concern is literal
quantum hardware inference and validation, we agree this would be a beautiful research
direction — one we can achieve only through a broader collaboration with the quantum
computing hardware community, which this symposium discussion could help initiate.

---

## Response to Reviewer 3 — Weak Reject

Citation is both an art and a science, and we appreciate the careful corrections. A clear
and complete bibliography is the perfect starting point from which to evaluate original
work — and we agree that precision in attribution matters.

Both issues have been addressed in the revision: the Eddins et al. 2026 reference now
lists all eleven authors in full, and the session detail has been removed from the
Chang & Ippoliti citation.

We would like to extend to Reviewer 3 the opportunity to engage with the original
contributions of the paper itself — the wavemap observable, the cross-entropy MPF
objective, and the α(t) frontier fitting — which were not addressed in the review.
We believe these contributions are substantive and relevant to the symposium, and we
welcome any scientific feedback.

---

## Note to the Editor

We sincerely thank the editor and all three reviewers for their time and effort in
providing this service to the community. We genuinely appreciate the careful reading
and the specific feedback — this is the kind of exchange that makes research better.

During the work on this paper, and through our broader research in the field, we believe
we have found something worth discussing with this community. The non-identity Pauli
weight n(v,t) is a probability distribution over the lattice that is exact where classical
simulation is most faithful, measurable on quantum hardware via zero-noise extrapolation,
and connects probability theory, information theory, and the space-time structure of
quantum entanglement propagation into a single observable. It tells you, site by site
and cycle by cycle, how noise deforms the operator lightcone — without model assumptions,
without device access, and without inner products.

Reading the reviews and through a short discussion among the authors, we have addressed
all mechanical and editorial concerns in the revision. Considering that the reviews address
only partially the novelty and the application of the ideas presented, we respectfully ask
the editor to consider whether this work — as a research proposal at the intersection of
classical AI, quantum simulation, and information theory — merits a place in the discussion
program, where ideas of this kind can find their community.
