# Databricks notebook source
# MAGIC %md
# MAGIC # Function 8
# MAGIC Input: 8D array (40, 8)
# MAGIC
# MAGIC Output: 1D array (40, )
# MAGIC
# MAGIC Optimisation goal: Maximise
# MAGIC
# MAGIC ### Descriptions of sample applications:
# MAGIC You’re optimising an eight-dimensional black-box function, where each of the eight input parameters affects the output, but the internal mechanics are unknown. 
# MAGIC
# MAGIC Your objective is to find the parameter combination that maximises the function’s output, such as performance, efficiency or validation accuracy. Because the function is high-dimensional and likely complex, global optimisation is hard, so identifying strong local maxima is often a practical strategy.
# MAGIC
# MAGIC For example, imagine you’re tuning an ML model with eight hyperparameters: learning rate, batch size, number of layers, dropout rate, regularisation strength, activation function (numerically encoded), optimiser type (encoded) and initial weight range. Each input set returns a single validation accuracy score between 0 and 1. Your goal is to maximise this score.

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
n_initial = 40  #number of initial observations given
best_so_far = np.maximum.accumulate(y)  #running maximum

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(y) + 1), y, 'o', alpha=0.5, label='Output each observation')
plt.plot(range(1, len(y) + 1), best_so_far, '-', c='red', label='Best output so far')
plt.axvline(n_initial + 0.5, ls='--', c='grey', label='Start of weekly queries')
plt.xlabel('Observation number')
plt.ylabel('Output (y)')
plt.title('Function 8: Best output over iterations')
plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.5))
plt.show()

# COMMAND ----------

#best input/output

best_idx = np.argmax(y)

print("Best input:", X[best_idx])
print("Best output:", y[best_idx])

# COMMAND ----------

# MAGIC %md
# MAGIC The description mentions that favouring exploitation around local maxima is usually a good strategy for a complex function as this one. I found this paper where it mentions reducing the search to a space that contains the 'good' local minima (in this case it will be the local maxima); it presents several techniques, one of which is defining a low-volume bounding box that contains all the 'good' observations and defining the space by the min and max of those observations.

# COMMAND ----------

print('Output ordered: ',np.argsort(y))

# COMMAND ----------

#let's take the top 4 outputs

X_top_4 = X[np.argsort(y)[-4:]]

print(X_top_4)

# COMMAND ----------

#top 4 outputs idx

top4_idx = np.argsort(y)[-4:]

print(top4_idx)

# COMMAND ----------

#best output over iterations
n_initial = 40  #number of initial observations given
best_so_far = np.maximum.accumulate(y)  #running maximum

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(y) + 1), y, 'o', alpha=0.5, label='Output each observation')
plt.plot(top4_idx + 1, y[top4_idx], 'o', alpha=0.5, label='Top 4 (define reduced box space)', c='orange', markersize=10)
plt.plot(range(1, len(y) + 1), best_so_far, '-', c='red', label='Best output so far')
plt.axvline(n_initial + 0.5, ls='--', c='grey', label='Start of weekly queries')
plt.xlabel('Observation number')
plt.ylabel('Output (y)')
plt.title('Function 8: Best output over iterations with highlighted Top 4')
plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.5))
plt.show()

# COMMAND ----------


#get the min and max for each dimension on this bounding box

x1_min = np.round(X_top_4[:,0].min(), 8) #x1 min to create grid from bounding box
x1_max = np.round(X_top_4[:,0].max(), 8) #x1 max to create grid from bounding box

x2_min = np.round(X_top_4[:,1].min(), 8)
x2_max = np.round(X_top_4[:,1].max(), 8)

x3_min = np.round(X_top_4[:,2].min(), 8)
x3_max = np.round(X_top_4[:,2].max(), 8)

x4_min = np.round(X_top_4[:,3].min(), 8)
x4_max = np.round(X_top_4[:,3].max(), 8)

x5_min = np.round(X_top_4[:,4].min(), 8)
x5_max = np.round(X_top_4[:,4].max(), 8)

x6_min = np.round(X_top_4[:,5].min(), 8)
x6_max = np.round(X_top_4[:,5].max(), 8)

x7_min = np.round(X_top_4[:,6].min(), 8)
x7_max = np.round(X_top_4[:,6].max(), 8)

x8_min = np.round(X_top_4[:,7].min(), 8)
x8_max = np.round(X_top_4[:,7].max(), 8)


print('x1_min: ', x1_min)
print('x1_max: ', x1_max)
print('x2_min: ', x2_min)
print('x2_max: ', x2_max)
print('x3_min: ', x3_min)
print('x3_max: ', x3_max)
print('x4_min: ', x4_min)
print('x4_max: ', x4_max)
print('x5_min: ', x5_min)
print('x5_max: ', x5_max)
print('x6_min: ', x6_min)
print('x6_max: ', x6_max)
print('x7_min: ', x7_min)
print('x7_max: ', x7_max)
print('x8_min: ', x8_min)
print('x8_max: ', x8_max)

# COMMAND ----------

#checking distance between points in bounding box
min_dist_x_top_4 = pdist(X_top_4).min()
max_dist_x_top_4 = pdist(X_top_4).max()

print('Min distance between points: ', min_dist_x_top_4)
print('Max distance between points:', max_dist_x_top_4)

# COMMAND ----------

#checking distance between points in original box
min_dist_x = pdist(X).min()
max_dist_x = pdist(X).max()

print('Min distance between points: ', min_dist_x)
print('Max distance between points:', max_dist_x)

# COMMAND ----------

# MAGIC %md
# MAGIC I used GP as optimisation technique. I don't have information about the model's noise or smoothness, I will favour exploration in the first runs and then start to balance with exploitation, and will use UCB as acquisition function. I will use Gaussian Process with RBF kernel, with length_scale_bounds (0.35, 2.0). Again I will use WhiteKernel as a means to assess the noise level.
# MAGIC The description mentions that favouring exploitation around local maxima is usually a good strategy for a complex function as this one. So I will run the model with very high and very low exploration-exploitation parameter before deciding.

# COMMAND ----------

#initialise the GP model

kernel = RBF(length_scale=0.5, length_scale_bounds=(0.35, 2.0)) + WhiteKernel() #length scale bounds allows optimisation between 0.35 and 2.0 (distance between points); the model will try to find the best value; lower bound just below the minimum distance between points and upper bound the space width. WhiteKernel() is used to estimate the noise level.
gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=9,
    random_state=42)

#fit the model

gpr.fit(X, y)

print(gpr.kernel_) #to see the parameters chosen by the model
print('Log marginal likelihood: ',gpr.log_marginal_likelihood_value_) 

# COMMAND ----------

# MAGIC %md
# MAGIC There is some noise level but it is very small compared to the signal.

# COMMAND ----------

# Create a grid of possible candidate points across the 8D search space
x1 = np.linspace(X_top_4[:,0].min(), X_top_4[:,0].max(), 6)
x2 = np.linspace(X_top_4[:,1].min(), X_top_4[:,1].max(), 6)
x3 = np.linspace(X_top_4[:,2].min(), X_top_4[:,2].max(), 6)
x4 = np.linspace(X_top_4[:,3].min(), X_top_4[:,3].max(), 6)
x5 = np.linspace(X_top_4[:,4].min(), X_top_4[:,4].max(), 6)
x6 = np.linspace(X_top_4[:,5].min(), X_top_4[:,5].max(), 6)
x7 = np.linspace(X_top_4[:,6].min(), X_top_4[:,6].max(), 6)
x8 = np.linspace(X_top_4[:,7].min(), X_top_4[:,7].max(), 6)

X1, X2, X3, X4, X5, X6, X7, X8 = np.meshgrid(x1, x2, x3, x4, x5, x6, x7, x8)

# Convert the grid into [x1, x2, x3, x4, x5, x6, x7, x8] for the GP
X_candidates = np.column_stack((X1.ravel(), X2.ravel(), X3.ravel(), X4.ravel(), X5.ravel(), X6.ravel(), X7.ravel(), X8.ravel()))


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
# MAGIC With beta = 10 the best candidate is at a corner of the reduced box space. The uncertainty here is high, which is consistent with being at a corner. This point is not close to the current best.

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
# MAGIC I will select the candidate from beta=1.96. The predicted mean is higher than the current best. It's the second highest predicted mean and the second highest predicted uncertainty, from the different beta. It balances exploration with exploitation, within the reduced box space. 6 of the 8 inputs are at the edges of the reduced box space.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Week 1 reflection:
# MAGIC
# MAGIC #### Principle used:
# MAGIC The description mentions that favouring exploitation around local maxima is usually a good strategy for a complex function as this one. I found a paper where it mentions reducing the search to a space that contains the 'good' local minima (in this case it will be the local maxima) (Perrone et al., 2019, NeurIPS); it presents several techniques, one of which is defining a low-volume bounding box that contains all the 'good' observations and defining the space by the min and max of those observations. The technique presented in the paper is based on using results from different experiments, however for this exercise I adapted the idea and created a reduced box space by limiting the grid space creation to the coordinates of the 4 best observations. I used the 40 original observations to fit the model and used the reduced box space for best candidate selection. This reduced box space follows the description suggestion of focusing the search around local maxima. I then used UCB as acquisition function which allowed me to balance exploration with exploitation in this reduced space. 
# MAGIC I used Gaussian Process with RBF kernel, with length_scale_bounds (0.35, 2.0) and WhiteKernel as a means to assess the noise level. The fitted lenght_scale was 1.0 and low noise.
# MAGIC
# MAGIC #### Function challenge assessment
# MAGIC The function is complex with 8 dimensions, and the description mentions that favouring exploitation around local maxima is usually a good strategy for a complex function as this one. The best candidates found with different values of beta, varying from 0.1 to 10, are on the reduced box space edges, mostly on x1, x3 and x7. This might mean that the model is trying to select a point outside the box.
# MAGIC
# MAGIC #### Strategy
# MAGIC I will keep the reduced box while queries improve on the best. If they stop improving, I will widen the box or return to the full space.
# MAGIC I will consider using EI in further runs.
# MAGIC
# MAGIC #### Values log
# MAGIC Best candidate - Query submitted:  0.056447-0.178900-0.022929-0.038786-0.796086-0.244341-0.163825-0.415031\
# MAGIC Predicted mean:  10.177374031297846\
# MAGIC Predicted std:  0.46080604126174296\
# MAGIC UCB value:  11.080553872170862\
# MAGIC Exploration - exploitation parameter:  1.96\
# MAGIC Length scale:  0.9956591193350653\
# MAGIC Noise level:  0.022230723320277812\
# MAGIC Best input: [0.05644741 0.06595555 0.02292868 0.03878647 0.40393544 0.80105533
# MAGIC  0.48830701 0.89308498]\
# MAGIC Best output: 9.598482002566342\
# MAGIC Number of observations used:  40

# COMMAND ----------

##Week one values log

print('Best candidate - Query submitted: ', candidate_submission)
print('Predicted mean: ', mean[best_ucb_idx])
print('Predicted std: ', std[best_ucb_idx])
print('UCB value: ', acquisition_function[best_ucb_idx])
print('Exploration - exploitation parameter: ', beta)
print('Length scale: ', gpr.kernel_.k1.length_scale)
print('Noise level: ', gpr.kernel_.k2.noise_level)

print("Best input:", X[best_idx]) #original best input
print("Best output:", y[best_idx]) #original best output

print('Number of observations used: ', len(y))