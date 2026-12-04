# Databricks notebook source
# MAGIC %md
# MAGIC #Function 4
# MAGIC
# MAGIC Input: 4D array (30, 4)
# MAGIC
# MAGIC Output: 1D array (30, )
# MAGIC
# MAGIC Optimisation goal: Maximise
# MAGIC
# MAGIC ###Descriptions of sample applications: 
# MAGIC Address the challenge of optimally placing products across warehouses for a business with high online sales, where accurate calculations are costly and only feasible biweekly. To speed up decision-making, an ML model approximates these results within hours. The model has four hyperparameters to tune, and its output reflects the difference from the expensive baseline. Because the system is dynamic and full of local optima, it requires careful tuning and robust validation to find reliable, near-optimal solutions.

# COMMAND ----------

#data handling and exploration
import numpy as np
import pandas as pd

from scipy.spatial.distance import pdist, cdist

#visualisation
import matplotlib.pyplot as plt

#GP
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, ConstantKernel, WhiteKernel

#acquisition function
from scipy.stats import norm

# COMMAND ----------

X = np.load('initial_inputs.npy')

y = np.load('initial_outputs.npy')

print('Input:', X)
print('Output: ',y)

# COMMAND ----------

#best output over iterations
n_initial = 30  #number of initial observations given
best_so_far = np.maximum.accumulate(y)  #running maximum

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(y) + 1), y, 'o', alpha=0.5, label='Output each observation')
plt.plot(range(1, len(y) + 1), best_so_far, '-', c='red', label='Best output so far')
plt.axvline(n_initial + 0.5, ls='--', c='grey', label='Start of weekly queries')
plt.xlabel('Observation number')
plt.ylabel('Output (y)')
plt.title('Function 4: Best output over iterations')
plt.legend()
plt.show()

# COMMAND ----------

#best input/output

best_idx = np.argmax(y)

print("Best input:", X[best_idx])
print("Best output:", y[best_idx])

# COMMAND ----------

#checking distance between points
min_dist_x = pdist(X).min()
max_dist_x = pdist(X).max()

print('Min distance between points: ', min_dist_x)
print('Max distance between points:', max_dist_x)

# COMMAND ----------

# MAGIC %md
# MAGIC The function description says 'full of local optima', this means the function is bumpy or rough. Because of this I will use Matern kernel and explore with 3 values of nu (0.5, 1.5, 2.5), from rough, to intermediate, to smooth. For length_scale I will use bounds (0.09, 1.5)
# MAGIC There is no information about noise, so I'll use WhiteKernel to check the noise_level and compare with the model predicted uncertainty.

# COMMAND ----------

#initialise the GP model - nu = 1.5

kernel = Matern(length_scale=0.1, length_scale_bounds=(0.09, 1.5), nu=1.5) + WhiteKernel() #length scale bounds allows optimisation between 0.09 and 1.5 (distance between points); the model will try to find the best value; lower bound just below the minimum distance between points and upper bound the space width. WhiteKernel() is used to estimate the noise level.
gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=9,
    random_state=42)

#fit the model

gpr.fit(X, y)

print(gpr.kernel_) #to see the parameters chosen by the model
print('Log marginal likelihood: ',gpr.log_marginal_likelihood_value_) 

# COMMAND ----------

#initialise the GP model - nu = 2.5

kernel_smooth = Matern(length_scale=0.1, length_scale_bounds=(0.09, 1.5), nu=2.5) + WhiteKernel()  #length scale bounds allows optimisation between 0.09 and 1.5 (distance between points); the model will try to find the best value; lower bound just below the minimum distance between points and upper bound the space width. WhiteKernel() is used to estimate the noise level.
gpr_smooth = GaussianProcessRegressor(kernel=kernel_smooth, normalize_y=True, n_restarts_optimizer=9,
    random_state=42)

#fit the model

gpr_smooth.fit(X, y)

print(gpr_smooth.kernel_) #to see the parameters chosen by the model
print('Log marginal likelihood: ',gpr_smooth.log_marginal_likelihood_value_) 

# COMMAND ----------

#initialise the GP model - nu = 0.5

kernel_rough = Matern(length_scale=0.1, length_scale_bounds=(0.09, 1.5), nu=0.5) + WhiteKernel()  #length scale bounds allows optimisation between 0.09 and 1.5 (distance between points); the model will try to find the best value; lower bound just below the minimum distance between points and upper bound the space width. WhiteKernel() is used to estimate the noise level.
gpr_rough = GaussianProcessRegressor(kernel=kernel_rough, normalize_y=True, n_restarts_optimizer=9,
    random_state=42)

#fit the model

gpr_rough.fit(X, y)

print(gpr_rough.kernel_) #to see the parameters chosen by the model
print('Log marginal likelihood: ',gpr_rough.log_marginal_likelihood_value_) 

# COMMAND ----------

# MAGIC %md
# MAGIC The best marginal likelyhood was achieved with nu=2.5, closely followed by nu=1.5, which indicates a smooth function, contradicting the assumption from the description. I will use nu=1.5 (intermediate function), as it returned the second higher log marginal likelihood. I will reavaluate in future runs.
# MAGIC Because the function description says the function has many peaks, I will favour exploration versus exploitation for a few iterations before exploiting around the best observation found.
# MAGIC The system raised a warning for the noise_level indicating potencially a low noise function. I will continue to assess this in the next runs.

# COMMAND ----------

# Create a grid of possible candidate points across the 4D search space
x1 = np.linspace(0, 0.999999, 31)
x2 = np.linspace(0, 0.999999, 31)
x3 = np.linspace(0, 0.999999, 31)
x4 = np.linspace(0, 0.999999, 31)

X1, X2, X3, X4 = np.meshgrid(x1, x2, x3, x4)

# Convert the grid into [x1, x2, x3, x4] for the GP
X_candidates = np.column_stack((X1.ravel(), X2.ravel(), X3.ravel(), X4.ravel()))


#predict the output
mean, std = gpr.predict(X_candidates, return_std=True)


# COMMAND ----------

print('Min uncertainty: ',std.min())
print('Max uncertainty: ',std.max())
print('Observations std: ', y.std())

# COMMAND ----------

#calculate the UCB
beta = 1.96 #exploration-exploitation trade-off

acquisition_function = mean + beta * std

#select best candidate
best_ucb_idx = np.argmax(acquisition_function)

best_candidate = X_candidates[best_ucb_idx]
candidate_submission = "-".join(f'{v:.6f}' for v in best_candidate)

print('Best candidate: ', candidate_submission)
print('Predicted mean: ', mean[best_ucb_idx])
print('Predicted std: ', std[best_ucb_idx])
print('UCB value: ', acquisition_function[best_ucb_idx])
print('Exploration - exploitation parameter: ', beta)
print('Length scale: ', gpr.kernel_.k1.length_scale)
print('Noise level: ', gpr.kernel_.k2.noise_level)


# COMMAND ----------

#calculate the UCB
beta_smaller = 0.1 #exploration-exploitation trade-off

acquisition_function_smaller = mean + beta_smaller * std

#select best candidate
best_ucb_idx_smaller = np.argmax(acquisition_function_smaller)

best_candidate_smaller = X_candidates[best_ucb_idx_smaller]
candidate_submission_smaller = "-".join(f'{v:.6f}' for v in best_candidate_smaller)

print('Best candidate: ', candidate_submission_smaller)
print('Predicted mean: ', mean[best_ucb_idx_smaller])
print('Predicted std: ', std[best_ucb_idx_smaller])
print('UCB value: ', acquisition_function_smaller[best_ucb_idx_smaller])
print('Exploration - exploitation parameter: ', beta_smaller)
print('Length scale: ', gpr.kernel_.k1.length_scale)
print('Noise level: ', gpr.kernel_.k2.noise_level)

# COMMAND ----------

#calculate the UCB
beta_large = 10 #exploration-exploitation trade-off

acquisition_function_large = mean + beta_large * std

#select best candidate
best_ucb_idx_large = np.argmax(acquisition_function_large)

best_candidate_large = X_candidates[best_ucb_idx_large]
candidate_submission_large = "-".join(f'{v:.6f}' for v in best_candidate_large)

print('Best candidate: ', candidate_submission_large)
print('Predicted mean: ', mean[best_ucb_idx_large])
print('Predicted std: ', std[best_ucb_idx_large])
print('UCB value: ', acquisition_function_large[best_ucb_idx_large])
print('Exploration - exploitation parameter: ', beta_large)
print('Length scale: ', gpr.kernel_.k1.length_scale)
print('Noise level: ', gpr.kernel_.k2.noise_level)

# COMMAND ----------

# MAGIC %md
# MAGIC Comparing exploration-exploitation trade-off parameters, we can see that with lower values of beta the predicted output is a new best maximum, whereas with a large beta (favouring exploration) the predicted value is very low and the uncertainty is at the model's maximum uncertainty and at the corner of the space. I will try other values of beta.

# COMMAND ----------

#calculate the UCB
beta_large2 = 5 #exploration-exploitation trade-off

acquisition_function_large2 = mean + beta_large2 * std

#select best candidate
best_ucb_idx_large2 = np.argmax(acquisition_function_large2)

best_candidate_large2 = X_candidates[best_ucb_idx_large2]
candidate_submission_large2 = "-".join(f'{v:.6f}' for v in best_candidate_large2)

print('Best candidate: ', candidate_submission_large2)
print('Predicted mean: ', mean[best_ucb_idx_large2])
print('Predicted std: ', std[best_ucb_idx_large2])
print('UCB value: ', acquisition_function_large2[best_ucb_idx_large2])
print('Exploration - exploitation parameter: ', beta_large2)
print('Length scale: ', gpr.kernel_.k1.length_scale)
print('Noise level: ', gpr.kernel_.k2.noise_level)

# COMMAND ----------

#calculate the UCB
beta_large3 = 4.5 #exploration-exploitation trade-off

acquisition_function_large3 = mean + beta_large3 * std

#select best candidate
best_ucb_idx_large3 = np.argmax(acquisition_function_large3)

best_candidate_large3 = X_candidates[best_ucb_idx_large3]
candidate_submission_large3 = "-".join(f'{v:.6f}' for v in best_candidate_large3)

print('Best candidate: ', candidate_submission_large3)
print('Predicted mean: ', mean[best_ucb_idx_large3])
print('Predicted std: ', std[best_ucb_idx_large3])
print('UCB value: ', acquisition_function_large3[best_ucb_idx_large3])
print('Exploration - exploitation parameter: ', beta_large3)
print('Length scale: ', gpr.kernel_.k1.length_scale)
print('Noise level: ', gpr.kernel_.k2.noise_level)

# COMMAND ----------

# MAGIC %md
# MAGIC From beta > 4.5, the predicted mean and uncertainty is fixed at\
# MAGIC Predicted mean:  -18.737847465467762\
# MAGIC Predicted std:  5.492912156405709
# MAGIC
# MAGIC Because the description says that the function is full of local optima, I will select the candidate from beta = 4.5, as it has the highest predicted uncertainty without selecting a point in a corner of the space. I will assess in next rounds.

# COMMAND ----------

# MAGIC %md
# MAGIC ##Week 1 reflection:
# MAGIC ####Principle used:
# MAGIC The function description says 'full of local optima', this means the function is bumpy or rough. Because of this I used Matern kernel and explored with 3 values of nu (0.5, 1.5, 2.5), from rough, to intermediate, to smooth. For length_scale I used bounds (0.09, 1.5). There is no information about noise, so I used WhiteKernel to check the noise_level and compare with the model predicted uncertainty.
# MAGIC The best marginal likelihood was achieved with nu=2.5, closely followed by nu=1.5, which indicates a smooth function, contradicting the assumption from the description - this might be due to the few number of observations. I used nu=1.5 (intermediate/bumpy function), as it returned the second higher log marginal likelihood and still assumes some peaks. I will re-evaluate in future runs. 
# MAGIC Comparing exploration-exploitation trade-off parameters, we can see that with lower values of beta (0.1, 1.96) the predicted output is a new best maximum, whereas with a large beta (>=5)(favouring exploration) the predicted value is very low and the uncertainty is at the model's maximum uncertainty and at the corner of the space. Because this is likely to be a function with many peaks (although not confirmed by the data yet), I will select the candidate from beta = 4.5, to balance exploration with exploitation in this first run and assess in next rounds.
# MAGIC
# MAGIC ####Function challenge assessment
# MAGIC A 4D function is harder to visualise, so this is a challenge with functions above 2D. 
# MAGIC Given the description of the function, that mentions 'full of local optima', I was expecting a rough function, however the results do not support this statement; this makes it challenging to evaluate the results.
# MAGIC
# MAGIC ####Strategy
# MAGIC I will assess how the model balances exploration with exploitation with varying values of beta, lowering its value in future rounds as I've explored the space and exploitation becomes more important. If week 1 result is better than the current best output, I will consider favour exploitation around that value, otherwise I'll keep favouring exploration in the initial runs, potentially exploring the space corners.
# MAGIC I will re-evaluate nu value in future runs. 
# MAGIC
# MAGIC ####Values log
# MAGIC Submitted candidate:  0.400000-0.433333-0.366666-0.466666\
# MAGIC Predicted mean:  -3.425245118325474\
# MAGIC Predicted std:  2.2795574219707624\
# MAGIC UCB value:  6.832763280542956\
# MAGIC Exploration - exploitation parameter:  4.5\
# MAGIC Length scale:  0.6980285059960789\
# MAGIC Noise level:  9.999999999999997e-06\
# MAGIC Best input: [0.578 0.429 0.426 0.249]\
# MAGIC Best output: -4.025542281908162\
# MAGIC Number of observations used:  30

# COMMAND ----------

##Week one values log

print('Submitted candidate: ', candidate_submission_large3)
print('Predicted mean: ', mean[best_ucb_idx_large3])
print('Predicted std: ', std[best_ucb_idx_large3])
print('UCB value: ', acquisition_function_large3[best_ucb_idx_large3])
print('Exploration - exploitation parameter: ', beta_large3)
print('Length scale: ', gpr.kernel_.k1.length_scale)
print('Noise level: ', gpr.kernel_.k2.noise_level)

print("Best input:", X[best_idx]) #original best input
print("Best output:", y[best_idx]) #original best output

print('Number of observations used: ', len(y))