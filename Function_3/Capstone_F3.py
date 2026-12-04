# Databricks notebook source
# MAGIC %md
# MAGIC #Function 3
# MAGIC
# MAGIC Input: 3D array (15, 3)
# MAGIC
# MAGIC Output: 1D array (15, ``)
# MAGIC
# MAGIC Optimisation goal: Maximise
# MAGIC
# MAGIC ###Descriptions of sample applications: 
# MAGIC
# MAGIC You’re working on a drug discovery project, testing combinations of three compounds to create a new medicine.
# MAGIC
# MAGIC Each experiment is stored in initial_inputs.npy as a 3D array, where each row lists the amounts of the three compounds used. After each experiment, you record the number of adverse reactions, stored in initial_outputs.npy as a 1D array.
# MAGIC
# MAGIC Your goal is to minimise side effects; in this competition, it is framed as maximisation by optimising a transformed output (e.g. the negative of side effects). 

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
n_initial = 15  #number of initial observations given
best_so_far = np.maximum.accumulate(y)  #running maximum

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(y) + 1), y, 'o', alpha=0.5, label='Output each observation')
plt.plot(range(1, len(y) + 1), best_so_far, '-', c='red', label='Best output so far')
plt.axvline(n_initial + 0.5, ls='--', c='grey', label='Start of weekly queries')
plt.xlabel('Observation number')
plt.ylabel('Output (y)')
plt.title('Function 3: Best output over iterations')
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
# MAGIC The outputs of the function we want to maximise are negatives (always?? or is it possible to have positive? if positive it would not be a negative side effect but a positive one, so it might be possible but not expected possibly). We are aiming for a negative value as close to zero as possible or a positive value (possibly but not likely).
# MAGIC I used a Gaussian Process as surrogate model and UCB as acquisition function to balance exploration with exploitation, favouring exploration initially as we have few observations.
# MAGIC From the distance between points I set length_scale_bounds (0.1, 1.5), with length_scale=0.2.
# MAGIC There is no information about the functions noise or smoothness, therefore I used a RBF kernel at this stage, and evaluate as I get more observations. I will add a WhiteKernel to see what information about the noise level (although not likely in the first run, with so few observations). Given that the data is observations from side effects on experimental drugs the patients response might have high variance, so I tried to assess if the function is noisy.
# MAGIC

# COMMAND ----------

#initialise the GP model

kernel = RBF(length_scale=0.2, length_scale_bounds=(0.1, 1.5)) + WhiteKernel() #length scale bounds allows optimisation between 0.1 and 1.5 (distance between points); the model will try to find the best value; lower bound just below the minimum distance between points and upper bound the space width. WhiteKernel() is used to estimate the noise level.
gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=9,
    random_state=42)

#fit the model

gpr.fit(X, y)

print(gpr.kernel_) #to see the parameters chosen by the model
print('Log marginal likelihood: ',gpr.log_marginal_likelihood_value_) 

# COMMAND ----------

# MAGIC %md
# MAGIC No warning with the noise_level, meaning the noise_level estimate is within bounds. The noise_level is small compared with the signal.

# COMMAND ----------

# Create a grid of possible candidate points across the 3D search space
x1 = np.linspace(0, 0.999999, 101)
x2 = np.linspace(0, 0.999999, 101)
x3 = np.linspace(0, 0.999999, 101)

X1, X2, X3 = np.meshgrid(x1, x2, x3)

# Convert the grid into [x1, x2, x3] for the GP
X_candidates = np.column_stack((X1.ravel(), X2.ravel(), X3.ravel()))


#predict the output
mean, std = gpr.predict(X_candidates, return_std=True)


# COMMAND ----------

print('Min uncertainty: ',std.min())
print('Max uncertainty: ',std.max())
print('Observations std: ', y.std())

# COMMAND ----------

# MAGIC %md
# MAGIC The model's predicted minimum uncertainty is small, so this indicates small noise, but we have few observations, so it might be that the model is not capturing it. I will reassess when we have more observations.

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

# MAGIC %md
# MAGIC With a small exploration/exploitation parameter (1.96) the best candidate uncertainty is closer to the model's maximum uncertainty and the predicted output is lower. This is consistent with slightly favouring exploration.
# MAGIC A large value (10) decreases the predicted output and increases the predicted uncertainty, bringing it closer the model's maximum uncertainty, though not by much.
# MAGIC A very small beta (0.1) clearly favours exploitation, with a value closer to the current best maximum and estimated uncertainty closer to the model's minimum.
# MAGIC I selected the candidate from a small (not smaller) exploration/exploitation parameter (1.96) as it favours exploration but not as strongly as the large beta.

# COMMAND ----------

# MAGIC %md
# MAGIC ##Week 1 reflection: 
# MAGIC
# MAGIC ####Principle used:
# MAGIC I used a Gaussian Process as surrogate model and UCB as acquisition function to balance exploration with exploitation, favouring exploration initially as we have few observations. From the distance between points I set length_scale_bounds (0.1, 1.5), with length_scale=0.2. There is no information about the functions noise or smoothness, therefore I used a RBF kernel at this stage, and evaluate as I get more observations. I added a WhiteKernel to see what information about the noise level it would return. No warning with the noise_level, meaning the noise_level estimate is within bounds. The noise_level is small compared with the signal.
# MAGIC I selected the candidate from a small (not smaller) exploration/exploitation parameter (1.96) as it favours exploration but not as strongly as the large beta.
# MAGIC
# MAGIC ####Function challenge assessment
# MAGIC A 3D function is harder to visualise, so this is a challenge with functions above 2D. It would be useful to know more about smoothness and noise of the function.
# MAGIC
# MAGIC ####Strategy
# MAGIC I will assess how the model balances exploration with exploitation with varying values of beta, lowering its value in future rounds as I've explored the space and exploitation becomes more important. If week 1 result is better than the current best output, I will consider favour exploitation around, otherwise I'll keep favouring exploration in the initial runs.
# MAGIC
# MAGIC ####Values log
# MAGIC Submitted value:  0.430000-0.350000-0.519999\
# MAGIC Predicted mean:  -0.05390331094226891\
# MAGIC Predicted std:  0.07331844592910672\
# MAGIC UCB value:  0.08980084307878025\
# MAGIC Exploration - exploitation parameter:  1.96\
# MAGIC Length scale:  0.22204549024086861\
# MAGIC Noise level:  0.0950298432304952\
# MAGIC Best input: [0.4926 0.6116 0.3402]\
# MAGIC Best output: -0.034835313350078584\
# MAGIC Number of observations used:  15

# COMMAND ----------

##Week one values log

print('Submitted value: ', candidate_submission)
print('Predicted mean: ', mean[best_ucb_idx])
print('Predicted std: ', std[best_ucb_idx])
print('UCB value: ', acquisition_function[best_ucb_idx])
print('Exploration - exploitation parameter: ', beta)
print('Length scale: ', gpr.kernel_.k1.length_scale)
print('Noise level: ', gpr.kernel_.k2.noise_level)

print("Best input:", X[best_idx]) #original best input
print("Best output:", y[best_idx]) #original best output

print('Number of observations used: ', len(y))