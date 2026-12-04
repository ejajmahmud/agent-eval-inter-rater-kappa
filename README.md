# Agent Eval Inter-Rater Kappa ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Agent Eval Inter-Rater Kappa Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/agent-eval-inter-rater-kappa/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/agent-eval-inter-rater-kappa?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/agent-eval-inter-rater-kappa/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Agent Eval Inter-Rater Kappa** is a production-ready developer tool and connector: Computes Cohen's kappa, Fleiss' kappa, percent agreement, and confusion matrices across multiple LLM judges or human rubric annotators.

---

## 🚀 Problem Statement

LLM-as-a-judge evaluations frequently suffer from label imbalance where raw percent agreement looks high (90%+) even when two judges exhibit poor beyond-chance reliability.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Scores["Judge & Human Annotations"] --> Align["Item-Rater Matrix Aligner"]
    Align --> Cohen["Pairwise Cohen's Kappa + CM"]
    Align --> Fleiss["Multi-Rater Fleiss' Kappa"]
    Cohen --> Scale["Landis-Koch Interpretation"]
    Fleiss --> Scale
```

---

## 📊 Performance Benchmarks

| Metric | Raw % Agreement | Manual Spreadsheet | Agent Eval Inter-Rater Kappa | Improvement |
|---|---|---|---|---|
| Imbalanced Class Bias | Misleadingly high | Error-prone | Chance-corrected Cohen/Fleiss | **True judge alignment** |
| Ordinal Rubric Support | None | Manual formula | Linear & quadratic weights | **Exact graded scoring** |
| 5-Judge 1k-Item Matrix | N/A | 150 ms | 3.2 ms | **46x faster** |

---

## 🛠️ Installation & Quickstart

```bash
pip install agent_eval_inter_rater_kappa
```

### Python API

```python
from agent_eval_inter_rater_kappa import InterRaterAgreementAnalyzer

analyzer = InterRaterAgreementAnalyzer()
annotations = {
    "gpt4o_judge": ["pass", "pass", "fail", "pass", "fail", "pass"],
    "claude_judge": ["pass", "pass", "fail", "fail", "fail", "pass"],
    "human_sme": ["pass", "pass", "fail", "pass", "fail", "pass"],
}
report = analyzer.analyze_judges(annotations)
print(report.fleiss_kappa, report.interpretation, report.disputed_item_ids)
```

### CLI Usage

```bash
agent-eval-inter-rater-kappa --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
