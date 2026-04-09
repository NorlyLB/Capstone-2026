# Capstone-2026
1. Cracking the Code of Student Engagement: An online learning platform lacks visibility into how different students engage with courses, resulting in ineffective one-size-fits-all teaching strategies, low course completion rates, and missed opportunities for timely intervention, which is sought to be mitigated by insights from clustering task.
   
3. Problem Statement: Can we identify distinct student segments based on their study time, login frequency, course progress, and engagement patterns to know learner profiles, allowing development of personalized support strategy to improve course completion rates and satisfaction level?
   
5. Dataset Source and Description: Kaggle: https://www.kaggle.com/datasets/maazshaikh05/online-learning-behavior-dataset) Description: Data is about online learning behavior of students
   
7. Installation Instructions: Load .ipynb and .csv file in one notebook
   
9. How to run the code: Open .ipynb file and run.
    
11. Results summary: K-Means was selected as the primary clustering algorithm over DBSCAN due to its more effective segmentation of the student data. The K-Means algorithm identified two primary student clusters: Cluster 0 [consistent & moderately engaged learners] and Cluster 1 [developing & potentially at-risk learners]. A critical observation from the cluster profiles is the remarkable similarity in the average values of primary numerical behavioral features (Age, Daily_Learning_Hours, Quizzes_Attempted, Assignments_Submitted, Course_Completion_Rate(%), Satisfaction_Score(1-5)) between the two clusters. This suggests that the clustering is driven by more subtle patterns, distributions, or perhaps interactions of categorical features captured by the Principal Components, rather than large discrepancies in these average metrics.
    
13. Author information: The author is a student of Asian Institute of Management's Post Graduate Diploma in Artificial Intelligence and Machine Learning. This is her Capstone Project for said course.
