# Court-Dynamics-Project-By-GhostBusters---323281

# CourtDynamics-GroupGhostbusters-315881
Court Dynamics: Unsupervised Discovery of NBA Player Roles

Team Members

Taha Berk Altin (Captain, 315881)

Fatma Sena Yildiz (323281)

Asmin Balku (321211)

1. Introduction & Business Objective

1.1 Introduction


In the modern NBA, the concept of "position" has become increasingly fluid. Traditional labels like Point Guard (PG) or Center (C) often fail to capture the functional role of a player on the court. For instance, a "Point Forward" like LeBron James operates as a primary playmaker despite being the size of a Power Forward, while a "Stretch Five" operates on the perimeter despite being a Center.
The goal of the Court Dynamics project is to move beyond these biological or historical labels. By applying Unsupervised Machine Learning to the basketball.db dataset, we aim to discover latent player archetypes based solely on statistical performance. This project specifically focuses on:
Clustering: Grouping players into performance tiers (e.g., "High-Usage Scorers" vs. "Defensive Specialists").
Outlier Detection: Identifying unique players who defy standard categorization.
League Structure: Analyzing how players from different eras (NBA vs. ABA) mathematically separate in the data.

1.2 The Business Objective 

The business objective of our project is to help basketball decision-makers in understanding player roles, long term development patterns and performance by providing a detailed analysis of the past court experiences. In addition our project especially highlights the exceptionally good players (superstars) and atypical players who doesnt fit the norm. In other words we aim to:

Assist scouts and front offices in identifying unique talent profiles or unconventional career paths that deserve particular attention and consideration,

Help coaches and trainers in measuring player performance in relation to historical role distributions and performances instead of simple averages,

Assist personalized growth and training strategies by recognizing the performance aspects that set a player apart from their anticipated role,

Establish a scalable basis for long-term observation, enabling teams to monitor how players transition between roles or deviate from usual trends as fresh season data is released.
Overall, our analysis places a strong emphasis on interpretability and long-term applicability, and designed to be used as a tool for making decisions rather than just being descriptive or predictive. For example, a coach might observe that a player classified as a low-usage role player (bench player) exhibits performance characteristics similar to historically high-impact roles when evaluated against cluster-based benchmarks. This allows trainers to design targeted development programs that strengthen the specific skills needed for the player to transition into a more demanding on-court role.


2. Methods: Data & Preprocessing

2.1 The Dataset

We utilized the basketball.db SQLite database, specifically determining that the player_regular_season_career table offered the most robust aggregate view of a player's historical impact.
Total Records: 3,784 unique player profiles.
Feature Selection: We extracted 18 numerical features covering three distinct facets of the game:
Offensive Production: pts (Points), asts (Assists), fgm (Field Goals Made), tpm (3-Pointers Made).
Defensive Metrics: reb (Rebounds), stl (Steals), blk (Blocks).
Durability/Volume: minutes(Total Minutes Played), gp (Games Played), turnover.

2.2 Data Cleaning & Preprocessing: Exploratory Data Analysis (EDA)

Before implementing any clustering algorithms, we performed a statistical and visual audit of the dataset to understand its structure, quality, and limitations.

A. Data Integrity & Integrity Checks

A.1.Missing Value Quantization (isnull().sum()) and Historical Data Limitations: We started by calculating the exact count of missing values per feature. This highlighted that specific defensive (blk, stl) and modern offensive (tpa) statistics had distinct gaps compared to basic stats like pts.

Historical Context of Missing Values: Our analysis of missing values revealed a distinct temporal pattern rather than random error. Specifically, the high volume of missing data in 3-Point Attempts (tpa) and 3-Point Made (tpm) is due to the fact that the NBA did not institute the Three-Point Line until the 1979–80 season. Additionally, defensive metrics like Steals (stl) and Blocks (blk) were not officially tracked until 1973, and Turnovers (turnover) were not recorded until 1977.
Significance: This confirms that these missing values represent "Structural Nulls" (the stat didn't exist). This finding reinforced our decision to use Median Imputation (imputing 0 for historical players) rather than dropping these rows, which would have catastrophically excluded all NBA legends prior to 1980.


A.2.Cardinality Check : We verified the unique values for each column to distinguish between continuous variables (like minutes) and categorical variables (like leag).

A.3.Visualizing Missingness (Heatmap):

Action: We generated a binary Heatmap (sns.heatmap) where yellow represented missing data.

Insight: The heatmap revealed that missing values were not random. They appeared in solid blocks corresponding to specific eras (e.g., pre-1980). This "Structural Missingness" confirmed that deleting these rows would bias the dataset against historical players, validating our decision to use imputation instead.

B. Univariate Analysis (Distributions & Outliers)

B.Descriptive Statistics : The summary statistics table provided the first evidence of extreme skewness. We observed that the Mean was consistently higher than the Median (50%), indicating a "heavy tail" of high performers.

B.1.Distribution Visualization:

Action: We plotted Histograms for every numerical feature.

Insight: The data follows a Power Law Distribution. The majority of players are clustered at the low end (short careers, low volume), while the curves extend far to the right. This confirmed that our data deviates significantly from a Normal (Gaussian) Distribution.


B.2.Outlier Detection (Boxplots):

Action: We utilized Boxplots to visualize the Interquartile Range (IQR).

Insight: The "Whiskers" of the boxplots were exceptionally long, with individual points floating far above the upper limit. These points visually identified the "Superstars" that DBSCAN would later classify as anomalies.


C. Multivariate Analysis (Relationships)


C.1.Correlation & Pairplots (sns.pairplot):


Action: We visualized the relationships between key metrics (Points vs. Minutes vs. Assists).

Insight: We observed strong linear relationships between volume metrics (e.g., Points and Minutes have a near-perfect positive correlation). This "Multicollinearity" suggested that many variables were measuring the same underlying factor ("Volume"), which justified our later use of PCA to reduce dimensionality.




3. Experimental Design:

3.1. Problem Definition and Our Approach

Since the NBA player data in the "Court Dynamics" project does not contain any pre-existing labels (such as "Good Player" or "Bad Player"), we structured this study as an Unsupervised Learning problem. Our central focus was on detecting the implicit structural dynamics and undefined player roles embedded in the data.
To capture different characteristics of the dataset, we did not rely on a single model but instead tested three distinct clustering approaches:
K-Means: To divide players into distinct, non-overlapping performance tiers.
DBSCAN: To detect the league's "exceptional" players who do not fit standard patterns.
Hierarchical Clustering: To observe the relationships and sub-branches between player groups.
Since we did not have "Ground Truth" labels to verify our results, we validated our models using mathematical metrics like the Silhouette Score and the Elbow Method. Additionally, to visualize our complex 18-dimensional dataset with the human eye, we used PCA (Principal Component Analysis) to reduce the dimensions to two.

3.2. Model Validation and Experimental Process

The most critical decision in clustering algorithms is determining how many parts to divide the data into (the number K). Instead of picking a random number, we listened to the mathematics of the data and employed two fundamental methods.

3.2.1. Selection of Optimal K with the Silhouette Method


For the K-Means algorithm, we plotted the error rate against the number of clusters. We were looking for that specific "breaking point" where the speed of error reduction suddenly slows down.
Our Analysis: The silhouette analysis was conducted for values of K ranging from 2 to 10. The results revealed a clear local maximum(peak) at K = 6, with a silhouette score of 0.5805, which was higher than the scores obtained for neighboring values of K. 

Our Decision: Based on this peak in the silhouette curve, K = 6 was selected as the optimal number of clusters, as it provides a better balance between cluster quality and interpretability without introducing unnecessary fragmentation.

<img width="841" height="490" alt="image" src="https://github.com/user-attachments/assets/b6cbc615-d2e4-44ce-9c76-dd9c2a24d875" />


We used the Silhouette Method to find the best number of clusters for the K-Means algorithm because this method measures both the stability within a cluster and the separation between clusters at the same time. This method works especially well for player performance data, where the goal is to make dense clusters while also making sure that different player jobs can be easily recognized. 
Why not K=2? Although K=2 gave the highest score mathematically (0.61), simply splitting the data into "Good Players" and "Bad Players" did not serve the purpose of our project as it resulted in an overly broad grouping that would fail to capture the diversity of player performance profiles. Among the higher values of K, K = 6 provided the best balance between separation and interpretability, outperforming K = 4 (0.5722) and K = 5 (0.5724) also since we can see the drastic drop after K=6 .
Based on the clearer and more discriminative signal provided by the silhouette scores, we selected  K = 6 as the optimal number of clusters. This choice allows our model to capture a richer set of player role archetypes while maintaining strong separation between clusters, resulting in a clustering structure that is both statistically sound and practically interpretable for basketball analysis. 


3.2.2. Elbow Method Analysis
We also analysed the Elbow Method by plotting inertia against the number of clusters. The inertia values showed a steep decline from K = 2 to K = 4 (from approximately 46,109 to 32,956), followed by a more gradual decrease for larger values of K. This pattern suggests diminishing returns in variance reduction beyond K = 4; however, the curve does not exhibit a sharp elbow point. Because inertia decreases monotonically as K increases and does not directly account for cluster separation, the elbow method alone was insufficient for selecting an optimal K in this context. 

<img width="778" height="488" alt="image" src="https://github.com/user-attachments/assets/a1b3337d-4edf-41ca-9877-fd0b8b1d214b" />



3.3. Algorithms Implemented and Findings

3.3.1. Algorithm 1: K-Means

We chose K-Means as the backbone of the project. This algorithm grouped players based on their distance to the 6 centroid points we determined.
Settings: We used the k-means method to prevent the initial centers from being selected randomly and giving incorrect results.
Result: The model successfully separated bench players, superstars, rotation players, and interestingly, the league distinction (ABA vs. NBA) very clearly. This was the most successful model for assigning players to specific "roles."

3.3.2. Algorithm 2: DBSCAN

While K-Means tries to force every player into a group, we used the DBSCAN algorithm to find those who "stray from the herd." Since this algorithm works based on density, it marks points that do not fit anywhere as "Noise" (-1).
Settings: We selected the parameters eps=2 and min_samples=5.
Findings:
Cluster -1 (Blue Points): The model isolated the legendary players who are far above the league average and marginal players who played very few games as "Noise."
How We Interpreted This: This is not an error, but rather a success. Because names like Michael Jordan or Wilt Chamberlain really cannot be fitted into an "average" cluster. DBSCAN allowed us to mathematically detect these exceptions (outliers).

3.3.3. Algorithm 3: Hierarchical Clustering

<img width="1335" height="646" alt="image" src="https://github.com/user-attachments/assets/96e90b6a-f2be-4e98-97a6-3fc34f8d572a" />



We applied Hierarchical Clustering (Agglomerative) to explore the natural structure of player careers and to provide a structural perspective on player similarity. This method iteratively merges players based on overall similarity, allowing us to observe how distinct career profiles group together without relying on a centroid-based approach.

Model Setup:
The clustering was performed on standardized player statistics using:

linkage = 'ward', which minimizes within-cluster variance at each merge step,

metric = 'euclidean', to measure distances between player profiles.

Based on the hierarchical structure observed in the dendrogram, the model was cut into four clusters, which represent the most stable and interpretable high-level groupings.

Cluster Structure Interpretation:
The resulting visualization (games played vs. total minutes) shows that the hierarchical model primarily separates players according to career length and total court involvement. One cluster captures players with very limited playing time and short careers, while another clearly isolates long-tenured players with exceptionally high minutes and game counts. The remaining clusters represent intermediate career profiles, distinguishing consistent rotation players from long-term starters.

Overall, the hierarchical clustering highlights that career duration and sustained usage are the dominant factors shaping player similarity. This confirms that player roles naturally form layered structures in the data and supports the existence of meaningful groupings driven by long-term performance patterns rather than short-term fluctuations.


3.3.4 Dendrogram for Dendrogram Analysis:

To examine the hierarchical structure of player similarity, we constructed a dendrogram using Ward linkage on the standardized feature space. The dendrogram reveals a clear large vertical separation at higher linkage distances, indicating a natural division of the data into a small number of stable groups. Cutting the hierarchy just below this major gap results in four clusters, which represent the most meaningful high-level partition of player career profiles. This confirms that the observed cluster structure is not arbitrary, but reflects genuine differences in career length and overall usage patterns.


<img width="1300" height="674" alt="image" src="https://github.com/user-attachments/assets/8c046f5b-e934-4ceb-8ea3-06d64ac6af8b" />



3.4. Visualization (PCA)
We had 18 different performance- related features like points, rebounds, assists, etc. Since it is impossible to imagine an 18-dimensional world, we used PCA (Principal Component Analysis) for reporting and visualization.
We can read the axes in our graphs as follows:
Horizontal Axis (PCA 1): Represents the player's volume (Usage rate, Minutes played). As you move to the right, the player's "stardom" increases.
Vertical Axis (PCA 2): Represents the differences in playing style (Bigs vs. Guards)

3.5. Outcomes
As a result of our experiments, we reached the following decision:

K-Means: K-Means provided the clearest and most interpretable segmentation by grouping players into six distinct roles based on career length, usage, and performance. The selection of K = 6 was supported by the Silhouette Method.

DBSCAN: DBSCAN was primarily useful for identifying exceptional and atypical players that do not conform to standard role patterns.

Hierarchical Clustering:Hierarchical clustering served as a validation tool, confirming that the K-Means clusters reflect the natural structure of the data.

Final Decision:Our analysis is centered on K-Means (K = 6), with DBSCAN and hierarchical clustering used for outlier detection and structural validation, respectively.


4. Results and Main Findings

4.1 Optimal Clustering Configuration (K-Means)

Based on our validation results, K = 6 was chosen as the optimal number of clusters for the K-Means model. The elbow analysis showed that the reduction in error slows down after lower values of K, but it did not point to a single clear choice. The silhouette analysis, however, showed a noticeable peak at K = 6, suggesting better separation between player groups.
Using K = 6 allows the model to capture more detailed player role groups without making the clustering overly complex. All further K-Means analyses and visualizations in this study are therefore based on this configuration.


4.2 Cluster Interpretation (K-Means Analysis)


<img width="946" height="568" alt="image" src="https://github.com/user-attachments/assets/6519e292-3c3a-4079-8896-ea72348ff63a" />



We grouped players into six distinct types using the K-Means algorithm with K = 6, based on the silhouette-based optimal configuration. By examining the average player (centroid) in each cluster, we identified the following player role profiles:
Cluster 0: The "Limited Career" Group
Stats: This group has the lowest averages in minutes played, games played, and overall statistical contribution.
Meaning: These players typically 4have short NBA careers or occupy the very end of team rotations. They may include late draft picks, two-way contract players, or individuals who never secured a stable role.
Finding: This cluster highlights how rare sustained NBA participation is. Most professional players do not remain in the league long enough to accumulate high career totals.
Cluster 1: The "Specialized Role Players"
Stats: Players in this group show low to moderate usage and minutes but consistent contributions in specific statistical areas.
Meaning: These are players with clearly defined responsibilities, such as defensive specialists, spot-up shooters, or situational contributors. They are not primary options but fulfill important tactical roles.
Finding: The existence of this cluster confirms that impact is not always reflected in high volume statistics, but can be role-specific.
Cluster 2: The "Superstars”
Stats: This group shows very high averages in minutes, games played, and offensive involvement, with a wider spread across statistics.
Meaning: These players function as primary offensive options or long-term focal points of their teams. Their careers are marked by heavy usage and sustained responsibility.
Type: “The First Option.” These players drive team performance over extended periods and define their era.
Cluster 3: The Atypical or Transitional Profiles (Outliers)
Stats: This is a relatively small cluster with unusual combinations of statistics that differ from the dominant patterns in the dataset.
Meaning: These players do not fit cleanly into standard role categories. They may represent transitional roles, unique career paths, or statistically uncommon performance profiles.
Finding: This cluster demonstrates the model’s ability to separate non-standard player types without forcing them into conventional groups.
Cluster 4: The "Core Rotation / Average Starters"
Stats: Players in this group have balanced contributions across games played, minutes, and efficiency, without extreme values.
Meaning: These are reliable starters or key rotation players who consistently contribute over multiple seasons. They form the backbone of team lineups without reaching superstar usage levels.
Finding: This cluster represents the most stable and interpretable “middle class” of NBA players.
Cluster 5: The "Experienced High-Minute Contributors"
Stats: This group contains players with high career minutes and games played, but slightly lower peak usage compared to Cluster 2.
Meaning: These are veteran players with long, productive careers. While not always the primary scoring option, they provide leadership, experience, and sustained on-court presence.
Finding: This cluster highlights the distinction between sustained longevity and peak dominance.
The six-cluster structure reveals a clear hierarchy of player roles, ranging from limited-career participants to specialized contributors, core starters, high-responsibility stars, and atypical profiles. This finer segmentation allows for a more nuanced understanding of player careers and avoids oversimplifying the diversity of performance patterns within professional basketball.


4.3 Outlier Detection (DBSCAN Findings)


<img width="910" height="571" alt="image" src="https://github.com/user-attachments/assets/77e7e82c-d6a9-48ec-8955-d38d8118ab61" />



While K-Means forced every player into a group, the DBSCAN algorithm allowed us to find players who did not fit into any group. 
The "Noise" Points (Cluster -1):
Observation: The algorithm labeled a small number of players as "-1". So we can identify them as "noise" or errors (meaning they are superstars).
Analysis: These players (e.g. legends like Michael Jordan or LeBron James) have stats that are so unique they don't have any "neighbors" in the data. They stand alone.
Conclusion: This confirms that "Superstar" is a mathematical anomaly here.  A normal evaluation model might fail to predict their value because they exist outside the normal range of data.

5. Conclusion

5.1 Conclusions: The "Court Dynamics" Framework

Take-Away Point:

Our work proves that a player's "biological" position (like Guard or Center) is less important than their Volume and Era. The data showed that the mathematical difference between a "Bench Guard" and a "Star Guard" is much bigger than the difference between a "Star Guard" and a "Star Center." Unsupervised learning grouped players primarily by their Impact Tier (how much they contributed) rather than their playing style. This means that for building a team, "Talent Level" is a stronger defining feature than "Position." Additionally, the model proved that historical context is critical by automatically separating players from the ABA league, showing that stats from different eras cannot be treated as the same


5.2 Projecting Trajectories

Our current model looks at a player's total career averages. To test our ideas further, we created a simple chart  that compares the performance profiles of the top 3 scorers in history.

Current Prototype: We grouped the data by player and calculated the average for important stats like games played, minutes, points, and rebounds.

Observation: The chart shows that "Superstars" (Cluster 1) have a specific shape. They have very high numbers for minutes and points, but they differ in other stats like assists or rebounds.

Limitation: This method combines a 20-year career into one single average number. This hides important details, like when a player started to decline or when they had their best season.

The "Growth Trajectories" (Next Step): 

One question not fully answered by our work is when a player transitions from one role to another. Our current model uses career totals, which flattens a player's entire development into a single static number. It does not show the difference between a player who was always a "Role Player" and one who started as a "Star" but declined. A natural next step for this research is to implement Time-Series Clustering. By tracking a player's stats season-by-season, we could build a predictive model to forecast the probability of a rookie developing into a "Cluster 1" superstar, providing valuable insight for scouts.



