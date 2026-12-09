# Class project requirements

CSCI 513: Autonomous Cyber-Physical Systems (instructional team: Jyo Deshmukh, Nick Zhao, Chenyu Zhou). The course's
description of the class project (copied 2026-11-20), followed by the final report template and its evaluation rubric
(copied 2026-12-08). The grade depends on these points, so check plans and the report against them.

## Purpose

Exercise in Model-based Design, Specification, Testing + Modern AI for Autonomy

- Write formal requirements
- Generate tests/proofs using verification/falsification/test generation
- Show the application of formal reasoning

## Expected outcome

- Design autonomy for something interesting
- Demonstrate that it works
- Show a test/verification/assurance strategy

## Projects that will earn a low grade

- Anything to do with automatic parking, flying one drone, simple extensions to Carla
  - Unless it is a drone carrying your car in a drone-friendly parking lot
- Projects that take an existing github repo, and demo that it works
  - And not much else …
- Projects that have only a machine learning focus (RL, MARL, without talking about safety)
- Projects that have no component of test generation/specifications/ assurance etc.
- Projects that seem doable by < 5 people

## Projects that will earn a high grade

- Experimenting with new simulators, new frameworks + serious design effort
- Projects that incorporate non-trivial specifications (everybody does reach-avoid)
- Projects that work on novel CPS applications
- Robust, working demos
- Project reports that could be polished for a conference publication
  - (e.g. CPS-IoT Week, ESWeek, CAV, ICRA, RSS, IROS, AAMAS, ICAPS + AI/ML/CV confs etc.)
- Theoretical work on foundations
- Light Theoretical work + Solid empirical results

## Final report template

Copied as given. The report follows these sections in this order; the bold names are the parts each section asks for.

- **Project title**, then the team member names.
- **Abstract.** In one paragraph, summarize the problem, its motivation, the approach taken, and the principal results
  or findings. The abstract should provide a high-level, self-contained description of the project.
- **1. Introduction**
  - **Motivation.** Introduce the problem setting and explain why the problem is important and challenging.
  - **Problem statement.** Precisely define the problem, including the relevant inputs, outputs, objectives, and
    requirements. Keep the problem definition separate from the proposed solution.
- **2. Background / Preliminaries and Related Work**
  - **Technical background.** Introduce the mathematical concepts, notation, models, and technical preliminaries
    needed to understand the rest of the report.
  - **Prior approaches.** Discuss relevant existing work, cite appropriate references, and explain how your project
    differs from or builds upon these approaches.
- **3. Solution Overview**
  - **System architecture.** Provide a high-level description of the proposed solution. Where appropriate, include an
    architecture diagram showing the main components and their interactions.
  - **Assumptions and constraints.** State the assumptions under which the solution operates and any relevant design,
    computational, or operational constraints.
- **4. Methods / Algorithms**
  - **Technical approach.** Describe the main methods and algorithms used in sufficient detail for a technically
    knowledgeable reader to understand them. Include equations, pseudocode, or formal definitions where appropriate.
  - **Novelty.** Clearly distinguish your own contributions from existing methods, tools, or algorithms.
- **5. Implementation**
  - **Software framework.** Describe the software stack, libraries, tools, simulators, and hardware, as applicable.
  - **Integration details.** Explain the new components you implemented, how existing components were integrated, and
    the nontrivial technical challenges you addressed.
- **6. Experimental Results**
  - **Experimental setup.** Describe the evaluation scenarios, datasets, metrics, baselines (where appropriate), and
    relevant experimental parameters.
  - **Quantitative results.** Present relevant graphs, plots, tables, simulation results, or other quantitative
    evidence. Label axes, units, legends, and captions clearly.
  - **Qualitative observations.** Include representative demonstrations, screenshots, or examples where useful.
    Explain what they illustrate.
  - **Analysis and discussion. This is important.** Interpret your results and explain what conclusions can be drawn
    from them. Discuss whether the results support your objectives, explain unexpected findings or failure cases, and
    identify limitations. Distinguish conclusions supported by evidence from conjectures.
- **7. Conclusion**
  - **Summary.** Summarize the principal contributions and findings, highlight the key challenge overcome, and briefly
    discuss limitations or promising directions for future work.
- **References**
  - **Sources.** List all cited papers, software, datasets, and other resources using a consistent citation style.
- **Appendices (optional)**
  - **Supplementary material.** Include lengthy derivations, additional experiments, or implementation details that
    would interrupt the flow of the main report.

**Emphasis on formal reasoning.** Throughout the report, explain how, where, and why formal reasoning was used. Formal
reasoning includes any mathematically rigorous technique, whether introduced in class or independently explored.
Explain the role of the technique, its assumptions, and what it enabled you to establish. Distinguish formal
guarantees from empirical evidence.

## Final report evaluation rubric

Copied as given. Total: 100 points.

### 1. Technical Rigor (35 points)

How rigorously and systematically did the team approach the problem?

- Precision and correctness of the problem formulation.
- Appropriateness and technical correctness of the proposed methods and algorithms.
- Meaningful use of formal reasoning and mathematically rigorous techniques.
- Justification of key design choices, assumptions, and constraints.

The sophistication of a technique is not necessarily an indicator of technical rigor. A simple technique used
correctly and insightfully may be more valuable than a sophisticated technique used superficially.

### 2. Empirical and/or Theoretical Results (35 points)

How convincingly does the team establish the effectiveness, properties, or limitations of its solution?

- Quality and appropriateness of the experimental methodology and/or theoretical analysis.
- Significance, correctness, and relevance of the results.
- Sufficient technical details to enable reproducibility.
- Quality of the analysis and discussion of results, including limitations and failure cases.

**The discussion of results is particularly important.** Simply presenting graphs, tables, proofs, or demonstrations
without discussing what can be concluded from them is insufficient.

Projects need not have both empirical and theoretical results. Negative or inconclusive results are acceptable if
accompanied by rigorous analysis and meaningful insights.

### 3. Context, Related Work, and Novelty (20 points)

How well does the team understand and position its work within the broader research or application area?

- Understanding of relevant prior work and existing approaches.
- Discussion of how the project relates to, differs from, or extends existing work.
- Clear articulation of the team's novel contributions.
- Relevance and accuracy of references and citations.

Novelty may arise from a new application domain, a new solution approach, a novel combination of existing methods, or
significant extensions to existing work.

### 4. Clarity and Quality of Technical Writing (10 points)

How effectively does the report communicate the technical content?

- Logical organization, clarity, and conciseness.
- Precision and consistency of technical explanations and mathematical notation.
- Quality and readability of figures, tables, and graphs.

We evaluate the effectiveness of technical communication, not proficiency in English. If generative AI tools are used,
the team remains responsible for the accuracy and quality of the resulting content. Generic, unnecessarily verbose, or
technically incorrect AI-generated content will lose points.

### Scoring guidelines

| Performance level | Technical Rigor | Results | Context | Writing |
|---|---|---|---|---|
| Excellent | 32–35 | 32–35 | 18–20 | 9–10 |
| Very good | 27–31 | 27–31 | 15–17 | 8 |
| Satisfactory | 21–26 | 21–26 | 12–14 | 6–7 |
| Needs improvement | 14–20 | 14–20 | 8–11 | 4–5 |
| Insufficient | 0–13 | 0–13 | 0–7 | 0–3 |
| Maximum | 35 | 35 | 20 | 10 |

The quality of a report is not measured by its length, the number of equations, references, or experiments it
contains. What matters is the substance, correctness, rigor, and insightfulness of the work.
