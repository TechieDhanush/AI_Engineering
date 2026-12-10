# CampusX — 100 Days of Machine Learning
## Module 1: Fundamentals (Days 01–10)

Companion revision notes based on the ten uploaded transcripts, in upload order. Examples, equations, code and interview prompts below are supplementary teaching material. Some automatic Hindi transcripts contain recognition errors; technical terms are normalized. Historical salary and market claims are not treated as current facts.

## Day 01 — What is Machine Learning?
Machine learning learns useful patterns from data instead of requiring a programmer to specify every prediction rule. In supervised training, features X and targets y are supplied to a learning algorithm, which produces a model f. Inference uses the model on new inputs: y_hat = f(X). Generalization means performing well on unseen observations.

**Vocabulary:** dataset (collection of observations), instance (one observation), feature (input variable), target (desired output), label (known target), algorithm (learning procedure), model (learned representation), parameter (learned quantity), training (learning), inference (prediction).

Traditional programming: input + explicit rules → output. Supervised ML: examples + known outputs + learning algorithm → model. For spam detection, fixed keyword rules become hard to maintain when messages evolve; a trained classifier can learn combinations of features. For image classification, enumerating every visual appearance is impractical. Data mining discovers useful hidden patterns, whereas exploratory analysis often uses summaries and plots. ML grew with data availability, computing power and algorithmic improvements.

Example: hours studied [1,2,3,4,5], marks [10,20,30,40,50]. A simple linear model learns marks = 10 × hours and predicts 60 for six hours. This is illustrative, not a causal claim.

```python
from sklearn.linear_model import LinearRegression
model = LinearRegression().fit([[1],[2],[3],[4],[5]], [10,20,30,40,50])
print(model.predict([[6]])) # [60.]
```

Clarification: a trained model does not automatically update when data changes. A model trained on two-number addition does not necessarily generalize to arbitrary-length input. Use deterministic code for exact arithmetic. The course emphasizes the entire product lifecycle, not only algorithms.

Interview: Algorithm vs model? Procedure vs learned result. Training vs inference? Learning vs applying learned knowledge.

## Day 02 — AI vs ML vs DL
AI encompasses systems that perform tasks associated with intelligence, including search, reasoning and rule-based systems. ML is a subset of AI that learns from data. DL is a subset of ML using multi-layer neural networks.

Symbolic AI encodes knowledge and rules explicitly. Example: a fixed if/else expert system. Rules can be difficult to enumerate and maintain. Traditional ML often needs domain-specific feature engineering; DL can learn hierarchical representations from raw data, such as image edges, textures and shapes. Neither approach is universally superior.

| Aspect | Traditional ML | DL |
|---|---|---|
| Data | Often smaller datasets | Often larger datasets |
| Features | Frequently engineered | Frequently learned |
| Compute | CPU often enough | GPU often useful |
| Tabular data | Often excellent | Problem dependent |
| Text/images/audio | Engineered representations often needed | Particularly effective |

ANI means task-oriented AI; AGI refers to proposed broad general intelligence. LLMs and transformers are deep learning; RAG is a system architecture; LangChain and LangGraph are development frameworks; MCP is an integration protocol; FastAPI is a web framework.

Interview: Is all AI ML? No, rule-based systems are counterexamples. Is DL always better? No; compare performance, data, cost and constraints.

## Day 03 — Types of ML by supervision
**Supervised learning:** known input-target pairs. Regression predicts numerical quantities (price, revenue, duration); classification predicts categories (spam, sentiment). Binary classification has two classes, multiclass has mutually exclusive alternatives, multilabel allows multiple simultaneous labels. Example: student IQ and CGPA as illustrative features, placement yes/no as target (not a recommended real hiring model).

**Unsupervised learning:** no explicitly supplied target labels. Clustering groups similar samples (customer segments); dimensionality reduction maps many features into fewer dimensions (PCA); anomaly detection identifies unusual observations (not necessarily fraud); association rule learning discovers co-occurrence. In 100 purchases, 30 include bread and butter, 20 include bread, butter and milk: support = 20/100 = 20%; confidence = 20/30 = 66.7%.

**Semi-supervised learning:** combines labelled and unlabelled examples. Example: 500 labelled images plus 9,500 unlabelled images. Pseudo-labelling trains on known labels, predicts additional labels, filters them, retrains and evaluates. Incorrect predictions can reinforce errors.

**Reinforcement learning:** an agent interacts with an environment, takes actions, receives rewards and learns a policy to maximize expected cumulative reward. State describes situation, action is a decision, reward is feedback, policy specifies action selection. Maze example: goal +100, wall -10, movement -1. Discounted return G = r1 + gamma*r2 + gamma²*r3 + ... .

**Supplement — self-supervised learning:** creates targets from the data itself; next-token prediction is a major LLM pretraining objective.

Interview: Predict revenue? Regression. Group unlabelled customers? Clustering. Learn through rewards? RL.

## Day 04 — Batch learning
Development is where code is built and tested; production serves real users. A batch-trained model learns from a collected dataset, is evaluated and deployed, and remains unchanged until an update. New data → collect/prepare → retrain → evaluate → deploy new version. Retraining can be daily, weekly or triggered by performance. A movie recommendation model can become stale as new movies and preferences emerge. A news feed updated only daily can miss fast-moving interests. Disconnected devices can be difficult to update.

Advantages: stable versions, easier pre-release evaluation, simpler architecture. Limitations: stale predictions, retraining expense, large dataset requirements, delayed updates. Batch training can use mini-batches internally; batch inference and real-time inference are separate from training strategy.

```python
from sklearn.linear_model import LinearRegression
m = LinearRegression().fit([[1],[2],[3],[4]], [10,20,30,40])
print(m.predict([[5]])) # [50.]
m.fit([[1],[2],[3],[4],[5]], [10,20,30,40,60])
print(m.predict([[5]])) # [56.]
```

Interview: Can batch-trained models serve real-time predictions? Yes.

## Day 05 — Online learning
Incremental learning updates existing parameters using individual observations or small batches. Initial model → validated new training data → incremental update → evaluation/monitoring. Examples include adaptive personalization and changing fraud patterns; actual commercial system architectures vary. Online learning does not imply internet access or automatic improvement.

Concept drift: P(Y|X) changes. Data drift: P(X) changes. Label drift: P(Y) changes. Learning rate eta controls parameter update magnitude: theta_new = theta - eta * gradient. For theta=10, gradient=4, eta=.1 gives 9.6; eta=.5 gives 8. Update cadence is a separate concept. Large updates can be unstable; small updates may adapt slowly.

Out-of-core learning handles data larger than RAM by reading manageable chunks and incrementally fitting supported estimators. A 50 GB dataset can be processed on an 8 GB RAM machine using sufficiently small chunks. Online learning can be used offline for this purpose.

```python
from sklearn.linear_model import SGDClassifier
m = SGDClassifier(random_state=42)
m.partial_fit([[1],[2],[8],[9]], [0,0,1,1], classes=[0,1])
m.partial_fit([[3],[4],[10],[11]], [0,0,1,1])
print(m.predict([[10]]))
```

Libraries: scikit-learn (supported partial_fit estimators), River (stream learning), Vowpal Wabbit. Risks: noisy/malicious inputs, forgetting, unstable updates, monitoring complexity. Mitigations: validation, controlled updates, checkpoints, rollback, anomaly detection and performance monitoring. Batch learning is often easier to validate; online learning may adapt faster but demands safeguards.

Interview: Online vs out-of-core? Update strategy vs memory constraint. Does new usage automatically improve a model? No.

## Day 06 — Instance-based vs model-based learning
Instance-based methods retain observations and compare new inputs to similar historical examples. KNN is a typical lazy learner. Model-based methods learn a representation (e.g. coefficients in regression), usually doing more work during training. Both can generalize.

Euclidean distance d(A,B)=sqrt(sum((Ai-Bi)^2)). Points (2,3) and (5,7) have distance sqrt(9+16)=5. KNN selects K nearest samples and can vote on their labels. Scale features to prevent large numerical units dominating distance. With neighbors [orange, orange, lemon] and K=3, predict orange. Model-based example: salary = 2*experience+3 (lakh), seven years predicts 17 lakh in a synthetic dataset.

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
X, y = [[1],[2],[3],[7],[8],[9]], [0,0,0,1,1,1]
print(KNeighborsClassifier(n_neighbors=3).fit(X,y).predict([[8]]))
print(LogisticRegression().fit(X,y).predict([[8]]))
```

Instance-based: often low training cost, expensive prediction and storage. Model-based: often higher training cost and faster inference, depending on algorithm. Three independent dimensions: supervision, update strategy and learning approach. Linear regression may be supervised + batch + model-based.

## Day 07 — Challenges in ML
1. Data collection: APIs, databases, permitted web scraping, instrumentation; ensure consent and access.
2. Insufficient data: a complex model with little data can lose to a simple model with sufficient relevant data; more data is not a guarantee. Use learning curves, collection, appropriate augmentation.
3. Non-representative data: training population differs from deployment population; sampling bias and distribution shifts. Example: a delivery model trained only in Bengaluru may fail in rural areas.
4. Poor data quality: missing values, duplicates, errors, inconsistent units, noisy labels. Validate schema, investigate missingness, clean data, use appropriate imputation.
5. Irrelevant features: noisy inputs can harm performance; feature selection removes unnecessary existing features; feature engineering creates or transforms inputs.
6. Overfitting: low training error, high unseen error; reduce complexity, regularize, obtain better data, cross-validate.
7. Underfitting: poor training and test performance; improve features, model capacity or training.
8. Software integration: model must connect with application, input schema, API, error handling and latency constraints.
9. Offline learning/deployment: model can become stale; monitor and schedule retraining or incremental updates.
10. Cost: data collection, annotation, training, inference, storage, maintenance and monitoring.

Example: training accuracy 99%, validation 70% suggests overfitting; 60% and 58% suggest underfitting (assuming suitable metric and task). Data leakage: information not available at prediction time enters training. Example: using actual delivery outcome to predict RTO before dispatch. Split data before fitting preprocessing. MLOps manages deployment, monitoring, versioning and model updates.

Interview: Why is high training accuracy insufficient? It does not demonstrate generalization. More data always better? No, relevance and quality matter.

## Day 08 — Applications of ML
B2C serves consumers, B2B serves business customers. ML creates value by predicting, ranking, detecting and optimizing decisions. Lecture sectors: retail, banking/finance, transportation, manufacturing, consumer internet and IMDb review sentiment.

| Sector | Use case | Inputs | Output | Evaluation |
|---|---|---|---|---|
| Retail | Demand forecasting | Sales, season, price | Units forecast | MAE |
| Retail | Recommendations | Interactions, products | Ranked items | Precision@K |
| Finance | Fraud detection | Transaction features | Risk score | Precision/recall |
| Transport | ETA prediction | Distance, traffic | Minutes | MAE |
| Manufacturing | Predictive maintenance | Vibration, heat | Failure risk | Recall, downtime |
| Consumer internet | Feed ranking | Engagement, context | Ranked posts | Relevance metrics |
| IMDb | Sentiment analysis | Review text | Positive/negative | F1 |

Retail example: forecast demand of 1,200 units instead of purchasing equal inventory for every item. Manufacturing: abnormal vibration can signal possible failure, enabling planned inspection. Sentiment: transform text into features, fit classifier, predict label. A business metric is not the same as a model metric; evaluate impact, costs, false positives and fairness.

## Day 09 — ML Development Life Cycle (MLDLC)
Analogous to SDLC, MLDLC guides end-to-end ML product development. The lecture presents nine steps; actual projects iterate between them.

1. Frame problem: objective, target, ML task, constraints, baseline, success metrics.
2. Gather data: databases, APIs, permitted scraping, user events, labels; document provenance.
3. Preprocess: correct types, duplicates, missing values, encoding, scaling as appropriate. Fit preprocessing only on training data.
4. EDA: study distributions, correlations, outliers, imbalance and potential biases with statistics and plots.
5. Feature engineering and selection: create informative features and remove irrelevant ones.
6. Train, evaluate, select model: split data; compare baseline and candidates; tune on validation data; final test on untouched data.
7. Deploy: package model and preprocessing, expose API or batch jobs; validate interfaces and latency.
8. Beta testing: limited release, evaluate behavior with real usage and monitor errors before expanding.
9. Optimize: use feedback, monitor drift, improve features, speed, cost and retrain as needed.

Example: e-commerce RTO prediction before dispatch. Target = returned to origin yes/no. Inputs available at order time: order value, payment mode, prior history, region. Avoid post-dispatch outcome leakage. Split chronologically, compare baseline, logistic regression and tree-based candidates; evaluate precision/recall, business intervention cost; deploy risk score API; beta test and monitor. RTO = return to origin. A risk score is not proof of a bad customer.

Metrics: accuracy=(TP+TN)/(TP+TN+FP+FN); precision=TP/(TP+FP); recall=TP/(TP+FN); F1=2PR/(P+R); MAE=mean(abs(y-y_hat)). In 100 orders, 10 RTOs, model flags 15 with 8 true RTOs: TP=8 FP=7 FN=2 TN=83; accuracy=91%, precision=53.3%, recall=80%, F1=64%. Always compare with baseline (90% accuracy from predicting no RTO for everyone).

Interview: When is a model project complete? Not at training; deployment and ongoing evaluation are essential. Validation vs test? Tune on validation, final assessment on held-out test.

## Day 10 — Data/ML job roles
Four roles arise from specialization across the lifecycle. Responsibilities overlap by company.

| Role | Primary responsibility | Typical tools/skills | Output |
|---|---|---|---|
| Data Engineer | Build reliable data pipelines/storage | SQL, Python, ETL, warehouses, Spark | Clean accessible datasets |
| Data Analyst | Interpret data and communicate insights | SQL, spreadsheets, statistics, BI | Dashboards and recommendations |
| Data Scientist | Experiment and develop predictive models | Python, statistics, ML, experimentation | Validated model/insights |
| ML Engineer | Integrate, deploy and operate ML systems | Python, ML, APIs, testing, containers, monitoring | Reliable production ML service |

Example: retailer forecasting demand. Data engineer consolidates order/inventory records, analyst explains sales patterns, scientist develops and evaluates forecast, ML engineer deploys and monitors it. Supplement: AI engineering may additionally involve LLM APIs, RAG, retrieval, evaluation, tool integration and safety. A portfolio should show a complete workflow, not merely notebooks. Role boundaries are not standardized; historical salary examples in the lecture are not current market evidence.

## Practice and revision
- Implement a linear regression toy example; explain fit/predict.
- Classify 10 business problems as regression, classification, clustering or RL.
- Compare SGDClassifier partial_fit and a batch-trained classifier.
- Calculate Euclidean distances and manually predict a KNN vote.
- Design an end-to-end spam or RTO classification project, including data leakage checks and monitoring.
- Explain all three independent ML classification dimensions without referring to notes.

## Official learning references (supplementary)
- https://scikit-learn.org/stable/user_guide.html
- https://riverml.xyz/
- https://vowpalwabbit.org/
