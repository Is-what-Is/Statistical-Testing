# Statistical test decision tree

This diagram shows how `recommend_statistical_test()` chooses a test. GitHub and
VS Code (with a Mermaid extension) render it automatically.

* **Normal?** means every Shapiro-Wilk test had p > significance level, i.e.
  there was *insufficient evidence to reject normality*.
* **Equal variances?** means Levene's test (median-centred) had p > significance level.
* **Sphericity?** means Mauchly's test had p > significance level.

```mermaid
flowchart TD
    START(["Choose the experimental design"]) --> DESIGN{"Design"}

    DESIGN -->|"1. Two independent groups"| N1{"Each group normal?"}
    N1 -->|"No"| MW["Mann-Whitney U test"]
    N1 -->|"Yes"| V1{"Equal variances?"}
    V1 -->|"Yes"| ST["Student's independent t-test"]
    V1 -->|"No"| WT["Welch's independent t-test"]

    DESIGN -->|"2. Three or more independent groups"| N2{"Each group normal?"}
    N2 -->|"No"| KW["Kruskal-Wallis test<br/>post-hoc: pairwise Mann-Whitney, Holm"]
    N2 -->|"Yes"| V2{"Equal variances?"}
    V2 -->|"Yes"| AOV["One-way ANOVA<br/>post-hoc: Tukey HSD"]
    V2 -->|"No"| WAOV["Welch's ANOVA<br/>post-hoc: Games-Howell"]

    DESIGN -->|"3. Two categorical predictors"| N3{"ANOVA residuals normal?"}
    N3 -->|"No"| ART["Aligned rank transform ANOVA"]
    N3 -->|"Yes"| V3{"Equal variances across<br/>factor combinations?"}
    V3 -->|"Yes"| TW["Two-way ANOVA"]
    V3 -->|"No"| RTW["Two-way ANOVA with<br/>HC3 robust standard errors"]

    DESIGN -->|"4. Paired / repeated measures"| K{"Number of measurement columns"}
    K -->|"2"| N4{"Differences normal?"}
    N4 -->|"Yes"| PT["Paired t-test"]
    N4 -->|"No"| WX["Wilcoxon signed-rank test"]
    K -->|"3 or more"| N5{"Model residuals normal?"}
    N5 -->|"No"| FR["Friedman test<br/>post-hoc: pairwise Wilcoxon, Holm"]
    N5 -->|"Yes"| S5{"Sphericity?"}
    S5 -->|"Yes"| RM["Repeated-measures ANOVA"]
    S5 -->|"No"| RMGG["Repeated-measures ANOVA<br/>Greenhouse-Geisser corrected"]
```

## Notes on the branches

| Branch | Why |
|---|---|
| Non-normal → rank-based test | Rank tests do not assume normality. They compare distributions; they compare medians only if the group distributions have the same shape. |
| Normal, unequal variances → Welch / HC3 | Welch's tests and HC3 standard errors keep the Type I error rate close to the nominal level when variances differ. |
| Two factors, non-normal → ART ANOVA | ART tests main effects *and* the interaction on aligned ranks. It needs a fully crossed design and can be liberal under strong heteroscedasticity or many ties. With large samples, two-way ANOVA (possibly HC3) is often adequate even with non-normal residuals. |
| Repeated measures, sphericity violated → GG correction | Correcting the degrees of freedom by epsilon is the standard remedy; it is not a reason to abandon the parametric test. |
| Post-hoc tests | Run automatically only after a significant omnibus result, with a multiple-comparison correction. |

Choosing a test manually (without the assumption checks) skips this tree; the
assumptions of the chosen test have then not been verified.
