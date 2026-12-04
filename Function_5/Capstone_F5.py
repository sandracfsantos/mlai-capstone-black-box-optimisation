# Databricks notebook source
# MAGIC %md
# MAGIC #Function 5
# MAGIC
# MAGIC Input: 4D array (20, 4)
# MAGIC
# MAGIC Output: 1D array (20, )
# MAGIC
# MAGIC Optimisation goal: Maximise
# MAGIC
# MAGIC ###Descriptions of sample applications:
# MAGIC You’re tasked with optimising a four-variable black-box function that represents the yield of a chemical process in a factory. The function is typically unimodal, with a single peak where yield is maximised. 
# MAGIC
# MAGIC Your goal is to find the optimal combination of chemical inputs that delivers the highest possible yield, using systematic exploration and optimisation methods.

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
n_initial = 20  #number of initial observations given
best_so_far = np.maximum.accumulate(y)  #running maximum

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(y) + 1), y, 'o', alpha=0.5, label='Output each observation')
plt.plot(range(1, len(y) + 1), best_so_far, '-', c='red', label='Best output so far')
plt.axvline(n_initial + 0.5, ls='--', c='grey', label='Start of weekly queries')
plt.xlabel('Observation number')
plt.ylabel('Output (y)')
plt.title('Function 5: Best output over iterations')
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
# MAGIC
# MAGIC The function description indicates that the function is typically unimodal, with a single peak where yield is maximised - the question is, is the current best value the peak? It asks for 'systematic exploration', this implies that that the current maximum value might not be the peak. I will favour exploration in the first runs and then start to balance with exploitation, and will use UCB as acquisitions function.
# MAGIC I will use Gaussian Process with RBF kernel, as the description implies a smooth function, with length_scale_boundaries (0.15, 1.5). Again I will use WhiteKernel as a mean to assess the noise level. 
# MAGIC
# MAGIC

# COMMAND ----------

#initialise the GP model

kernel = RBF(length_scale=0.3, length_scale_bounds=(0.15, 1.5)) + WhiteKernel() #length scale bounds allows optimisation between 0.15 and 1.5 (distance between points); the model will try to find the best value; lower bound just below the minimum distance between points and upper bound the space width. WhiteKernel() is used to estimate the noise level.
gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=9,
    random_state=42)

#fit the model

gpr.fit(X, y)

print(gpr.kernel_) #to see the parameters chosen by the model
print('Log marginal likelihood: ',gpr.log_marginal_likelihood_value_) 

# COMMAND ----------

# MAGIC %md
# MAGIC The system does not return a warning for the noise and it's not as low as in other functions. The length_scale is long (for a space 0 to 1) consistent with a smooth one peak function.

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

#distance from candidate to the current best observation
dist_to_best = np.linalg.norm(best_candidate - X[best_idx])

#distance from candidate to the nearest observation
dist_to_nearest = cdist([best_candidate], X).min()

print('Distance to best observation: ', dist_to_best)
print('Distance to nearest observation: ', dist_to_nearest)

# COMMAND ----------

# MAGIC %md
# MAGIC The best candidate when using an exploration-exploitation of 1.96 is close to the current best observation. I will increase exploration to beta = 10.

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
# MAGIC This seems to indicate that the best area to explore is near a corner of the space. Both best candidate values are close to the best current point. I will select the one less close and with higher uncertainty, although the predicted mean is lower than the current best value, to explore that area a bit more.

# COMMAND ----------

# MAGIC %md
# MAGIC ##Week 1 reflection:
# MAGIC ####Principle used:
# MAGIC The function description indicates that the function is typically unimodal, with a single peak where yield is maximised - the question is, is the current best value the peak? It asks for 'systematic exploration', this implies that that the current maximum value might not be the peak. I will favour exploration in the first runs and then start to balance with exploitation, and will use UCB as acquisitions function. 
# MAGIC I will use Gaussian Process with RBF kernel, as the description implies a smooth function, with length_scale_boundaries (0.15, 1.5). Again I will use WhiteKernel as a mean to assess the noise level. A length scale 0.51 suggests a smooth function, consistent with the description; noise small.
# MAGIC I calculated the best candidate using beta= 1.96 and beta=10. Both give a best candidate in the space near a corner. This seems to indicate that the best area to explore is near a corner of the space. I will select the one less close and with higher uncertainty, although the predicted mean is lower than the current best value, to explore that area a bit more.
# MAGIC
# MAGIC ####Function challenge assessment
# MAGIC The best value is close to the corner and the model is clearly pointing to explore that area. The maximum might be at or very near the corner/edge of the space. The model is most uncertain at the edges, so it's challenging to know if the candidate value is truly a potential best value or just an area unexplored.
# MAGIC
# MAGIC ####Strategy
# MAGIC In the next run I will assess again different values of exploration-exploitation. If the query output value is high will continue to explore that corner, if it's low I will explore nearer to the current best value.
# MAGIC
# MAGIC ####Values log
# MAGIC Best candidate:  0.866666-0.999999-0.999999-0.999999\
# MAGIC Predicted mean:  471.1046486213352\
# MAGIC Predicted std:  248.14379054817582\
# MAGIC UCB value:  2952.5425541030936\
# MAGIC Exploration - exploitation parameter:  10\
# MAGIC Length scale:  0.5123802123857424\
# MAGIC Noise level:  0.2274949932742225\
# MAGIC Best input: [0.224 0.846 0.879 0.879]\
# MAGIC Best output: 1088.8596181962705\
# MAGIC Number of observations used:  20

# COMMAND ----------

##Week one values log

print('Best candidate: ', candidate_submission_large)
print('Predicted mean: ', mean[best_ucb_idx_large])
print('Predicted std: ', std[best_ucb_idx_large])
print('UCB value: ', acquisition_function_large[best_ucb_idx_large])
print('Exploration - exploitation parameter: ', beta_large)
print('Length scale: ', gpr.kernel_.k1.length_scale)
print('Noise level: ', gpr.kernel_.k2.noise_level)

print("Best input:", X[best_idx]) #original best input
print("Best output:", y[best_idx]) #original best input

print('Number of observations used: ', len(y))