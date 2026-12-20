# MetaForge

MetaForge predicts the yield strength of refractory high-entropy alloys made of Ti, Zr, Hf, V, Nb, Ta, Cr, Mo and W, at 25 °C and at 1000 °C.

Web app: [metaforge-web.onrender.com](https://metaforge-web.onrender.com). It runs on a free server, so the first load can take about a minute.

[![The MetaForge web app](docs/assets/demo_screenshot.png)](https://metaforge-web.onrender.com)

The manuscript and the research proposal for the next phase are not public yet. If you want to read them, email me at ahedorsolomon@gmail.com.

## Results

The data is 239 measured yield strengths of 72 single-phase BCC alloys from the open MPEA dataset, tested between −269 and 1600 °C. Later papers often repeat an earlier result, so I count each repeated value once.

### Strength model

Maresca and Curtin's edge-dislocation theory has no fitted parameters. On the training alloys it explains 37% of the variance, and only 10% on the alloys first reported in 2019. I trained a gradient-boosting model on the theory's errors and added the two together. The combined model gets R² = 0.70 on alloys it has not seen, 0.59 on alloy systems it has not seen and 0.67 on the 2019 alloys. It also came first in all 20 cross-validations with other random folds. Its 90% conformal intervals covered 85 to 90% of the measurements. The intervals are wide, 900 to 980 MPa on average.

With so few alloys the scores move a little when anything small changes. Over the repeated cross-validations the combined model's R² ranged from 0.57 to 0.71.

The model fails below 0 °C, where it predicts about 480 MPa too low. All 15 of those tests are on one alloy from one paper, so when that alloy is left out the model has no cold data to learn from. A prediction below zero is reported as zero.

### Universal ML potentials

CHGNet, MACE and SevenNet get the lattice parameters of the nine elements within 1.7%. Their shear elastic constants are too soft, by a median factor of 2.6 and up to 50, and six of the 54 values are negative, which means the BCC lattice is unstable. When I feed their elastic constants into the strength theory, R² drops below zero. For now the theory needs measured elastic constants.

### Alloy design

I ran a multi-objective search (NSGA-II) for strong, light alloys. On its own it picks Zr-W alloys, which would likely form Laves phases, so I added a phase rule learned from the element pairs that appear in reported single-phase alloys. With the rule, the strong alloys it finds are all Ti-Zr-V-Mo alloys, most of them with Hf. One short search gives a different list each time, so the script merges eight long ones from different random starts.

The one I would test first is Ti25Zr25Hf14V20Mo16. Of the candidates between the known ductile and brittle alloys, it is the one closest to an alloy that has been tested hot, rounded to whole percentages. The model predicts 755 MPa at 1000 °C (90% interval 456 to 1232 MPa) and its density is 7.64 g/cm³. Per unit of density, that prediction is higher than the strongest alloys measured at 1000 °C, HfMoNbTaZr and HfMoTaTiZr, but the low end of the interval is not. The search also finds stronger candidates, but most of them are predicted to beat every alloy in the data tested at 900 °C or above, and I don't trust the model that far. Ti-Zr-V alloys lose most of their strength between 600 and 1000 °C, though (NbTiVZr goes from 834 to 58 MPa), so I want to see this alloy tested before I trust the number.

## Running it

The strength models and the design search need one Python environment (pymatgen, matminer, scikit-learn, pymoo). The ML potentials have heavier dependencies, so I run those in a second environment with CHGNet, MACE and SevenNet. Each script says which one it needs.

```bash
python -m pip install -r requirements.txt              # main environment
python -m pip install -r requirements-potentials.txt   # second environment, only for the potentials
```

```bash
python scripts/build_rhea_dataset.py              # measured strengths -> data/processed/rhea_strength.csv
python scripts/strength_models.py                 # theory, ML and hybrid models -> results/strength_models.csv
python scripts/robustness_checks.py               # repeated folds, Ti-Zr-V holdout
python scripts/bootstrap_comparison.py            # uncertainty of the model ranking
python scripts/mlip_elements.py chgnet mace sevennet    # potentials on the nine elements
python scripts/mlip_alloys.py mace                # potentials on 15 alloy supercells
python scripts/mlip_strength_inputs.py            # potential inputs fed into the theory
python scripts/phase_domain.py                    # element-pair phase rule
python scripts/design_nsga2.py                    # design search -> results/design_pareto.csv
python scripts/design_nsga2.py --constraints phase         # without the high-temperature limit
python scripts/design_nsga2.py --constraints composition   # without the phase rule either
python scripts/design_search_check.py             # does the search give the same answer from other random starts?
python scripts/make_figures.py                    # figures from the result files
python scripts/export_web_model.py                # copies the hybrid model into the web app
python scripts/independent_check.py               # recomputes the main numbers with separate code
python -m pytest tests                            # library tests
```

To run the web app on your own machine:

```bash
cd MetaForge-Web
python app.py        # then open http://127.0.0.1:5000
```

On Windows you can also double-click `run.bat` in that folder, or `run_tests.bat` to run all the tests.

## Repo layout

```text
data/processed/     the strength dataset and its data card
metaforge/          the strength theory, the phase rule and the potential helpers
scripts/            everything that produces a number in results/
results/            CSV outputs and logs
MetaForge-Web/      the web app (Flask) and its tests
tests/              library tests
run_master.py,      an earlier exploration across several alloy families
notebooks/
```

## Next

- Make one of the Ti-Zr-Hf-V-Mo alloys and test it in compression between 600 and 1000 °C.
- Fine-tune a potential on a few DFT elastic constants and check whether the softening goes away.
- Extend the model to corrosion-resistant and lightweight high-entropy alloys.

## Data and references

- Yield strengths: C.K.H. Borg et al., *Scientific Data* 7 (2020) 430, the open MPEA dataset.
- Strength theory: F. Maresca and W.A. Curtin, *Acta Materialia* 182 (2020) 235–249, with element data from C. Lee et al., *Nature Communications* 12 (2021) 5474.
- Potentials: CHGNet (B. Deng et al., *Nature Machine Intelligence* 5 (2023) 1031), MACE-MP-0 (I. Batatia et al., arXiv:2401.00096) and SevenNet-0 (Y. Park et al., *J. Chem. Theory Comput.* 20 (2024) 4857). On their softening, see B. Deng et al., *npj Computational Materials* 11 (2025) 9.
- Intervals: Y. Romano, E. Patterson and E.J. Candès, conformalized quantile regression, NeurIPS 2019.

## License and contact

MIT License. Solomon Ahedor, Department of Materials and Metallurgical Engineering, KNUST, Ghana. ahedorsolomon@gmail.com
