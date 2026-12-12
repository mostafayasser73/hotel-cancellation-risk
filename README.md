# Hotel Booking Cancellation | ML Project (Classification)

Predict, at booking time, whether a hotel booking will be cancelled (`is_canceled`), explain the score, and use it in a Streamlit app.

**Live app:** <https://hotel-cancellation-risk-ml.streamlit.app> (Streamlit Community Cloud, Python 3.12)

## Files
| File | Content |
|---|---|
| `Hotel_Cancellation_Project.ipynb` | Full workflow, sections 1–8 + appendix (problem, cleaning, EDA, preprocessing, 3 models, tuning, evaluation, XAI, saving) |
| `hotel_bookings.csv` | Dataset (119,390 bookings × 32 columns) |
| `app.py` | Streamlit application |
| `models/hotel_model.joblib` | Saved fitted pipeline (preprocessing + tuned Random Forest) and metadata — created by the notebook |
| `requirements.txt` | Python packages |
| `.streamlit/config.toml` | App colour theme |

`.venv/` is only the local Python environment: do not submit it; it is re-created with the commands below.

## Dataset provenance
* Kaggle: <https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand>
* Original article: Antonio, Almeida & Nunes (2019), *Hotel booking demand datasets*, Data in Brief 22, 41–49, <https://doi.org/10.1016/j.dib.2018.11.126> — licence CC BY 4.0.
* Two hotels in Portugal (City Hotel, Resort Hotel), arrivals July 2015 – August 2017, from the hotels' property-management systems; personal data removed by the authors.
* The CSV here is the same file as on Kaggle (downloaded from the public TidyTuesday mirror, 2020-02-11).

## Reproducible commands
From this folder:
```bash
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute --inplace Hotel_Cancellation_Project.ipynb
python -m streamlit run app.py
```
The second command re-runs the notebook (≈ 2 minutes) and re-creates `models/hotel_model.joblib`. You can also open the notebook in Jupyter / VS Code and *Run All*. The app opens at <http://localhost:8501>. The same app is also deployed online at the live link above.

## Results (summary)
| Model | Default CV F1 | Tuned CV F1 | CV ROC-AUC (default) |
|---|---|---|---|
| Logistic Regression | 0.495 | 0.579 | 0.794 |
| **Random Forest** (selected) | 0.592 | **0.635** | 0.830 (tuned: 0.838) |
| KNN | 0.542 | 0.537 | 0.772 |

Holdout test: accuracy 0.774, precision 0.570, recall 0.723, **F1 0.638, ROC-AUC 0.844**. The success criteria fixed before training (F1 ≥ 0.70, ROC-AUC ≥ 0.85) were not met; this is reported honestly in the notebook. Outputs are labelled *risk scores* (not calibrated probabilities) because the calibration check shows the model over-estimates risk.

## Demo steps
1. Run `python -m streamlit run app.py` (opens at <http://localhost:8501>).
2. Press **Check cancellation risk** with the form empty → a friendly error lists the required fields (days booked in advance, price per night) instead of crashing.
3. Press **🔴 Risky example** (Groups booking, *Non Refund* deposit, 200 days ahead), then **Check cancellation risk** → red **HIGH risk** card, suggested action, and "Why this result?" cards showing that the *Non Refund* deposit and the *Groups* booking raise the risk a lot.
4. Press **🟢 Safe example** (direct booking 5 days ahead, parking + 2 special requests) → green **LOW risk** card; the main reason is the parking space (without it the score would rise from 0.04 to 0.21).
5. Set **Adults = 0** (no children) → "A booking needs at least one guest".
6. Open the **📊 About the model** tab → test metrics, permutation-importance chart and limitations.

Rarely used inputs (channel, customer type, meal, room, guest history ...) are under **More details** and already filled with the most typical values.

## Limitations
Two Portuguese hotels, 2015–2017 data; behaviour drifts over time (lower ROC-AUC for 2017); the *Non Refund* pattern is specific to these hotels; parking requests may be partly recorded on arrival. Decision-support only: use the score for reminders and overbooking, never to refuse or penalise guests.
