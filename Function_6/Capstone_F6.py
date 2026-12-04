# Databricks notebook source
# MAGIC %md
# MAGIC #Function 6
# MAGIC Input: 5D array (20, 5)
# MAGIC
# MAGIC Output: 1D array (20, )
# MAGIC
# MAGIC Optimisation goal: Maximise
# MAGIC
# MAGIC ###Descriptions of sample applications:
# MAGIC You’re optimising a cake recipe using a black-box function with five ingredient inputs, for example flour, sugar, eggs, butter and milk. Each recipe is evaluated with a combined score based on flavour, consistency, calories, waste and cost, where each factor contributes negative points as judged by an expert taster. This means the total score is negative by design. 
# MAGIC
# MAGIC To frame this as a maximisation problem, your goal is to bring that score as close to zero as possible or, equivalently, to maximise the negative of the total sum.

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
plt.title('Function 6: Best output over iterations')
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
# MAGIC There isn't much information about the function - challenge.
# MAGIC The maximum is at -0.71 with one other observation close.
# MAGIC Because there isn't much information about the function I will favour exploration in the first runs and then start to balance with exploitation, and will use UCB as acquisition function. I will use Gaussian Process with RBF kernel, with length_scale_boundaries (0.25, 2.0). Again I will use WhiteKernel as a means to assess the noise level.

# COMMAND ----------

#initialise the GP model

kernel = RBF(length_scale=0.35, length_scale_bounds=(0.25, 2.0)) + WhiteKernel() #length scale bounds allows optimisation between 0.25 and 2.0 (distance between points); the model will try to find the best value; lower bound just below the minimum distance between points and upper bound the space width. WhiteKernel() is used to estimate the noise level.
gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=9,
    random_state=42)

#fit the model

gpr.fit(X, y)

print(gpr.kernel_) #to see the parameters chosen by the model
print('Log marginal likelihood: ',gpr.log_marginal_likelihood_value_) 

# COMMAND ----------

# MAGIC %md
# MAGIC The system does not raise a warning for the noise. There is some noise but still much lower than the signal.

# COMMAND ----------

# Create a grid of possible candidate points across the 5D search space
x1 = np.linspace(0, 0.999999, 16)
x2 = np.linspace(0, 0.999999, 16)
x3 = np.linspace(0, 0.999999, 16)
x4 = np.linspace(0, 0.999999, 16)
x5 = np.linspace(0, 0.999999, 16)

X1, X2, X3, X4, X5 = np.meshgrid(x1, x2, x3, x4, x5)

# Convert the grid into [x1, x2, x3, x4, x5] for the GP
X_candidates = np.column_stack((X1.ravel(), X2.ravel(), X3.ravel(), X4.ravel(), X5.ravel()))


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
# MAGIC With beta 1.96 the predicted mean is -0.65, better than the current best, with medium predicted uncertainty. 
# MAGIC The distance to nearest observation and to the best observation is slightly larger than the min distance between points. This could mean a smooth function, maybe this observation is in the same peak as the current best observation.
# MAGIC Let me see with a higher beta to favour exploration.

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
# MAGIC With a very large beta, the candidate is in an area quite further away from the best observation, with very high uncertainty. This is near a corner of the space.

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

#distance from candidate to the current best observation
dist_to_best_large2 = np.linalg.norm(best_candidate_large2 - X[best_idx])

#distance from candidate to the nearest observation
dist_to_nearest_large2 = cdist([best_candidate_large2], X).min()

print('Distance to best observation: ', dist_to_best_large2)
print('Distance to nearest observation: ', dist_to_nearest_large2)

# COMMAND ----------

# MAGIC %md
# MAGIC This candidate obtained with a large beta value (5) is lower than the current best and than the best candidate with beta=1.96. With a higher uncertainty but not much higher, and further away than the current best candidate with beta=1.96 but not too far. This might be a good candidate for the first query with a balance of exploration and exploitation, favouring exploration but keeping away from the space corners.

# COMMAND ----------

#calculate the UCB
beta_small = 0.1 #exploration-exploitation trade-off

acquisition_function_small = mean + beta_small * std

#select best candidate
best_ucb_idx_small = np.argmax(acquisition_function_small)

best_candidate_small = X_candidates[best_ucb_idx_small]
candidate_submission_small = "-".join(f'{v:.6f}' for v in best_candidate_small)

print('Best candidate: ', candidate_submission_small)
print('Predicted mean: ', mean[best_ucb_idx_small])
print('Predicted std: ', std[best_ucb_idx_small])
print('UCB value: ', acquisition_function_small[best_ucb_idx_small])
print('Exploration - exploitation parameter: ', beta_small)
print('Length scale: ', gpr.kernel_.k1.length_scale)
print('Noise level: ', gpr.kernel_.k2.noise_level)

# COMMAND ----------

#distance from candidate to the current best observation
dist_to_best_small = np.linalg.norm(best_candidate_small - X[best_idx])

#distance from candidate to the nearest observation
dist_to_nearest_small = cdist([best_candidate_small], X).min()

print('Distance to best observation: ', dist_to_best_small)
print('Distance to nearest observation: ', dist_to_nearest_small)

# COMMAND ----------

# MAGIC %md
# MAGIC With a very small beta, favouring exploitation, the best candidate is better than the current best and than the best candidate with 1.96, with not high uncertainty. We can see exploitation is clearly favoured, with the candidate closer to the best observation.

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC If I select the very low beta (0.1), I might find a new best, but I will not learn much about the space. I think I will keep the current strategy of favouring exploration and select the value obtained with beta=5. 
# MAGIC I will keep in mind that the original best seems to be around a peak, for exploitation in the next run if this week's query return a lower output. If I go with exploitation I might try with EI as the acquisition function.

# COMMAND ----------

# MAGIC %md
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ### Week 1 reflection:
# MAGIC
# MAGIC #### Principle used:
# MAGIC I used a Gaussian Process with RBF kernel, with length_scale_bounds (0.25, 2.0). Again I used WhiteKernel as a means to assess the noise level. For the acquisition function I used UCB to balance exploration with exploitation. The system does not raise a warning for the noise. There is some noise but still much lower than the signal.
# MAGIC
# MAGIC #### Function challenge assessment
# MAGIC There was no information about the noise or smoothness of the function and from the description no assumptions could be implied.
# MAGIC
# MAGIC #### Strategy
# MAGIC I kept the strategy used for the other functions, of favouring exploration. The query I selected for the first run is not likely to be a best value but it might tell something about the space.
# MAGIC If this week's query return a lower output I will re-assess if I'll keep exploring in areas of greater uncertainty or if I balance exploration with exploitation a bit more, or even if I exploit the space around the original best.
# MAGIC
# MAGIC #### Values log
# MAGIC Best candidate - Query submitted:  0.133333-0.266666-0.400000-0.866666-0.000000\
# MAGIC Predicted mean:  -0.9418713961988828\
# MAGIC Predicted std:  0.3954934958549349\
# MAGIC UCB value:  1.0355960830757915\
# MAGIC Exploration - exploitation parameter:  5\
# MAGIC Length scale:  0.47333357446474295\
# MAGIC Noise level:  0.041625316261802894\
# MAGIC Best input: [0.7281861  0.15469257 0.73255167 0.69399651 0.05640131]\
# MAGIC Best output: -0.7142649478202404\
# MAGIC Number of observations used:  20

# COMMAND ----------

##Week one values log

print('Best candidate - Query submitted: ', candidate_submission_large2)
print('Predicted mean: ', mean[best_ucb_idx_large2])
print('Predicted std: ', std[best_ucb_idx_large2])
print('UCB value: ', acquisition_function_large2[best_ucb_idx_large2])
print('Exploration - exploitation parameter: ', beta_large2)
print('Length scale: ', gpr.kernel_.k1.length_scale)
print('Noise level: ', gpr.kernel_.k2.noise_level)

print("Best input:", X[best_idx]) #original best input
print("Best output:", y[best_idx]) #original best output

print('Number of observations used: ', len(y))