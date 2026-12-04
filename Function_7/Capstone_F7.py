# Databricks notebook source
# MAGIC %md
# MAGIC #Function 7
# MAGIC Input: 6D array (30, 6)
# MAGIC
# MAGIC Output: 1D array (30, )
# MAGIC
# MAGIC Optimisation goal: Maximise
# MAGIC
# MAGIC ###Descriptions of sample applications:
# MAGIC You’re tasked with optimising an ML model by tuning six hyperparameters, for example learning rate, regularisation strength or number of hidden layers. The function you’re maximising is the model’s performance score (such as accuracy or F1), but since the relationship between inputs and output isn’t known, it’s treated as a black-box function. 
# MAGIC
# MAGIC Because this is a commonly used model, you might benefit from researching best practices or literature to guide your initial search space. Your goal is to find the combination of hyperparameters that yields the highest possible performance.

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
plt.title('Function 7: Best output over iterations')
plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.5))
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
# MAGIC I used GP as optimisation technique. I don't have information about the model's noise or smoothness, I will favour exploration in the first runs and then start to balance with exploitation, and will use UCB as acquisition function. I will use Gaussian Process with RBF kernel, with length_scale_bounds (0.15, 2.0). Again I will use WhiteKernel as a means to assess the noise level.

# COMMAND ----------

#initialise the GP model

kernel = RBF(length_scale=0.25, length_scale_bounds=(0.15, 2.0)) + WhiteKernel() #length scale bounds allows optimisation between 0.15 and 2.0 (distance between points); the model will try to find the best value; lower bound just below the minimum distance between points and upper bound the space width. WhiteKernel() is used to estimate the noise level.
gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=9,
    random_state=42)

#fit the model

gpr.fit(X, y)

print(gpr.kernel_) #to see the parameters chosen by the model
print('Log marginal likelihood: ',gpr.log_marginal_likelihood_value_) 

# COMMAND ----------

# MAGIC %md
# MAGIC The system raised a warning for the noise level, meaning the model is trying to find a lower value.

# COMMAND ----------

# Create a grid of possible candidate points across the 6D search space
x1 = np.linspace(0, 0.999999, 10)
x2 = np.linspace(0, 0.999999, 10)
x3 = np.linspace(0, 0.999999, 10)
x4 = np.linspace(0, 0.999999, 10)
x5 = np.linspace(0, 0.999999, 10)
x6 = np.linspace(0, 0.999999, 10)

X1, X2, X3, X4, X5, X6 = np.meshgrid(x1, x2, x3, x4, x5, x6)

# Convert the grid into [x1, x2, x3, x4, x5, x6] for the GP
X_candidates = np.column_stack((X1.ravel(), X2.ravel(), X3.ravel(), X4.ravel(), X5.ravel(), X6.ravel()))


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

# MAGIC %md
# MAGIC The best candidate from optimiser with beta=1.96 is close to a corner.

# COMMAND ----------

#distance from candidate to the current best observation
dist_to_best = np.linalg.norm(best_candidate - X[best_idx])

#distance from candidate to the nearest observation
dist_to_nearest = cdist([best_candidate], X).min()

print('Distance to best observation: ', dist_to_best)
print('Distance to nearest observation: ', dist_to_nearest)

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

#distance from candidate to the current best observation
dist_to_best_large = np.linalg.norm(best_candidate_large - X[best_idx])

#distance from candidate to the nearest observation
dist_to_nearest_large = cdist([best_candidate_large], X).min()

print('Distance to best observation: ', dist_to_best_large)
print('Distance to nearest observation: ', dist_to_nearest_large)

# COMMAND ----------

# MAGIC %md
# MAGIC I will favour exploration and select the candidate from beta=10. The value is unlikely to be higher than the current best but it has high uncertainty and will allow me to explore that area of the space.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Week 1 reflection:
# MAGIC
# MAGIC #### Principle used:
# MAGIC I used a Gaussian Process with RBF kernel, with length_scale_bounds (0.15, 2.0). Again I used WhiteKernel as a means to assess the noise level. For the acquisition function I used UCB to balance exploration with exploitation, favouring exploration in this first run. The system raised a warning for the noise.
# MAGIC
# MAGIC #### Function challenge assessment
# MAGIC The description tells us it's hyperparameters tuning but nothing else about the function. The model estimates low noise, this might be due to the low number of points for a 6D.
# MAGIC
# MAGIC #### Strategy
# MAGIC As with other models I will favour exploration in the initial runs. I will continue to assess different values of beta.
# MAGIC
# MAGIC #### Values log
# MAGIC Best candidate - Query submitted:  0.222222-0.222222-0.444444-0.222222-0.333333-0.888888\
# MAGIC Predicted mean:  0.670601626634828\
# MAGIC Predicted std:  0.2819878241069523\
# MAGIC UCB value:  3.4904798677043507\
# MAGIC Exploration - exploitation parameter:  10\
# MAGIC Length scale:  0.28131917759916863\
# MAGIC Noise level:  9.999999999999997e-06\
# MAGIC Best input: [0.05789554 0.49167222 0.24742222 0.21811844 0.42042833 0.73096984]\
# MAGIC Best output: 1.3649683044991994\
# MAGIC Number of observations used:  30

# COMMAND ----------

##Week one values log

print('Best candidate - Query submitted: ', candidate_submission_large)
print('Predicted mean: ', mean[best_ucb_idx_large])
print('Predicted std: ', std[best_ucb_idx_large])
print('UCB value: ', acquisition_function_large[best_ucb_idx_large])
print('Exploration - exploitation parameter: ', beta_large)
print('Length scale: ', gpr.kernel_.k1.length_scale)
print('Noise level: ', gpr.kernel_.k2.noise_level)

print("Best input:", X[best_idx]) #original best input
print("Best output:", y[best_idx]) #original best output

print('Number of observations used: ', len(y))