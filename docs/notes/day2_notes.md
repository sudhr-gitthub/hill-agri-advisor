# Day 2 Notes — Crop Recommendation, Bi-LSTM Stacking, Ablation, and Domain Gap

## 1. What we did today
Today we trained and tested AI models to recommend the best crop for a farm plot. We first compared 6 standard machine learning models using 5-fold cross-validation. Then we built a deep learning Bi-LSTM model in PyTorch and stacked it with tree models. Finally, we ran ablation tests, domain-gap tests, and a real-weather check across all 7 Tamil Nadu locations.

## 2. Why we did it
Reviewers rejected our earlier paper because it had no real numbers. They wanted proof of how terrain helps, whether our Bi-LSTM stack actually beats simpler models, and how we handle the gap between lowland data and hill farms. Today's experiments give honest, measured answers to every one of those questions.

## 3. Key words
> KEY WORDS
> **Classification**: Predicting a category name (like "tea" or "rice") from input numbers.
> **Accuracy vs. Macro F1**: Accuracy is total % right; Macro F1 gives equal weight to every crop so no crop is ignored.
> **Cross-Validation (5-Fold)**: Splitting data into 5 parts, training on 4, testing on 1, and repeating 5 times for a fair score.
> **Overfitting**: When a model memorizes training answers like a student memorizing exact past exam questions instead of learning the rules.
> **Ensemble & Stacking**: Combining multiple models (like a team of doctors) where a final judge (meta-learner) reads their votes.
> **Bi-LSTM**: A neural network that reads a 7-day weather sequence forward and backward to remember patterns, like reading a story from start to finish and back to understand the whole week.
> **Ablation Study**: Removing one part of a system (like terrain or Bi-LSTM) to measure if that part truly helps.
> **Domain Gap**: The drop in accuracy when a model trained on one place (lowland plains) is tested on a new place (high hills).

## 4. Step by step
1. **Cleaned and scaled data safely**: We checked physical limits (0 bad rows) and fitted our scaler only inside training folds so test data never leaked.
2. **Trained 6 baseline models**: We tested Logistic Regression, Decision Tree, Naive Bayes, SVM, Random Forest, and XGBoost on Kaggle-only, full 32-crop base, and full 32-crop terrain datasets.
3. **Built synthetic 7-day weather windows**: Since our table only had 1 row per sample, we generated 7-day temperature, humidity, and rainfall sequences around each row (labelled synthetic).
4. **Trained the terrain-aware Bi-LSTM stack**: The Bi-LSTM read the 7-day weather, a small dense network read soil + terrain, and both joined before predicting. Out-of-fold probabilities were fed to XGBoost and Random Forest.
5. **Ran ablation and domain-gap tests**: We measured what happens without terrain, without Bi-LSTM, and when transferring from lowland (< 700 m) to hills (>= 1000 m).
6. **Saved the best model and checked 7 locations**: Random Forest won on 5-fold CV macro F1 (0.9581), and we checked its top-3 crops using real NASA POWER monthly weather.

## 5. Simple diagram made with text
```
[7-Day Weather] ---> [Bi-LSTM Branch] ----+
                                          +---> [Concatenate] ---> [Bi-LSTM Probs]
[Soil + Terrain] --> [Dense Branch] ------+                             |
                                                                        v
                                               [Tabular + Probs] ---> [XGBoost / RF]
```

## 6. Today's results in a small table
| Experiment / Model | Accuracy | Macro F1 | Honest Takeaway |
|---|---|---|---|
| Random Forest (Full + Terrain) | 94.70% | 0.9581 | Best overall model by 5-fold CV |
| XGBoost (Full + Terrain) | 94.16% | 0.9531 | Very close second |
| Full Stack (Bi-LSTM + XGBoost) | 93.92% | 0.9494 | Beats Bi-LSTM alone, trails RF |
| Stack without Terrain | 92.43% | 0.9364 | Terrain adds +0.0130 F1 |
| Bi-LSTM Alone (Terrain) | 91.51% | 0.9242 | Needs tree meta-learner to shine |
| Domain Gap: Lowland Only -> Hills | 10.15% | 0.1405 | Fails without hill data |
| Domain Gap: Lowland + All Hill | 88.34% | 0.8539 | Recovers on unseen hill plots |

## 7. 5 possible viva questions with easy answers
1. **What is the difference between Accuracy and Macro F1?**
   Accuracy counts total correct predictions. Macro F1 computes the F1 score for each of the 32 crops separately and averages them, so rare or harder crops matter equally.
2. **Why did you fit StandardScaler inside each CV fold?**
   If we scale using the whole dataset first, test-fold averages leak into training. Fitting only on the 4 training folds keeps the test fold truly unseen.
3. **What does the Bi-LSTM do in your architecture?**
   It reads 7 days of temperature, humidity, and rain forward and backward, like a farmer remembering how the whole week's weather felt, and joins that with soil and terrain features.
4. **Did the Bi-LSTM beat Random Forest in your ablation study?**
   Honestly, no: Random Forest got 0.9595 macro F1 vs. 0.9494 for the Bi-LSTM stack. Because the dataset is static tabular rows with synthetic 7-day windows, tree models already split the features cleanly.
5. **What did the domain-gap experiment prove?**
   A model trained only on lowland farms (< 700 m) got just 10.15% accuracy on hill plots (>= 1000 m). Adding hill data raised accuracy to 88.34%, proving hill-specific training data is essential.

## 8. Explain to a friend in 5 lines
Today we taught our computer to recommend the best crop out of 32 lowland and hill crops. We tested 6 standard models and also built a Bi-LSTM neural network that reads a 7-day weather sequence alongside soil and terrain. Our honest ablation test showed that terrain features help (+1.3% F1), and Random Forest was the strongest model overall at 95.8% macro F1. We also proved that a model trained only on plains fails on hills (10% accuracy) unless we include hill data (88% accuracy). Finally, we checked our model on real NASA weather for all 7 Tamil Nadu locations.
