# Databricks notebook source
# MAGIC %md
# MAGIC #Function 2
# MAGIC
# MAGIC Input: 2D array 
# MAGIC
# MAGIC Output: 1D array 
# MAGIC
# MAGIC Optimisation goal: Maximise
# MAGIC
# MAGIC ###Descriptions of sample applications: 
# MAGIC 	
# MAGIC Imagine a black box, or a mystery ML model, that takes two numbers as input and returns a log-likelihood score. Your goal is to maximise that score, but each output is noisy, and depending on where you start, you might get stuck in a local optimum. 
# MAGIC
# MAGIC To tackle this, you use Bayesian optimisation, which selects the next inputs based on what it has learned so far. It balances exploration with exploitation, making it well suited to noisy outputs and complex functions with many local peaks.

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
n_initial = 10  #number of initial observations given
best_so_far = np.maximum.accumulate(y)  #running maximum

plt.figure(figsize=(7, 4))
plt.plot(range(1, len(y) + 1), y, 'o', alpha=0.5, label='Output each observation')
plt.plot(range(1, len(y) + 1), best_so_far, '-', c='red', label='Best output so far')
plt.axvline(n_initial + 0.5, ls='--', c='grey', label='Start of weekly queries')
plt.xlabel('Observation number')
plt.ylabel('Output (y)')
plt.title('Function 2: Best output over iterations')
plt.legend()
plt.show()

# COMMAND ----------

#plot initial observations - week 1

plt.scatter(X[:, 0], X[:, 1], c=y, s=100)
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.colorbar(label='Output (y)')
plt.xlabel('x1')
plt.ylabel('x2')
plt.title('Function 2: Initial observations')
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
# MAGIC The description of the function explicitly say that the function is noisy >> use WhiteKernel component in the kernel (which can estimate the global noise level from the data). It also implicitly say that it has many peaks >> not smooth?? use Matern ( generalisation of the RBF; It has an additional parameter (nu) which controls the smoothness of the resulting function.)
# MAGIC The hyperparameters of the kernel are optimized when fitting the GaussianProcessRegressor by maximizing the log-marginal-likelihood (LML) - used this to evaluate the effect of the nu parameter, to compare nu=0.5 (very rough, jagged) with nu=1.5 (once differentiable, fairly bumpy) and with nu=2.5 (Twice differentiable, smoother).

# COMMAND ----------

#initialise the GP model - nu = 1.5 (intermediate; bumpy)

kernel = Matern(length_scale=0.09, length_scale_bounds=(0.07, 1), nu=1.5) + WhiteKernel() #length scale bounds allows optimisation between 0.07 and 1 (distance between points); the model will try to find the best value; lower bound just below the minimum distance between points and upper bound the space width. WhiteKernel() is used to estimate the noise level.
gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=9,
    random_state=42)

#fit the model

gpr.fit(X, y)

print(gpr.kernel_) #to see the parameters chosen by the model
print('Log marginal likelihood (nu=1.5): ',gpr.log_marginal_likelihood_value_)

# COMMAND ----------

#initialise the GP model - nu = 0.5 (very rough)

kernel_rough = Matern(length_scale=0.09, length_scale_bounds=(0.07, 1), nu=0.5) + WhiteKernel() #length scale bounds allows optimisation between 0.07 and 1 (distance between points); the model will try to find the best value; lower bound just below the minimum distance between points and upper bound the space width. WhiteKernel() is used to estimate the noise level.
gpr_rough = GaussianProcessRegressor(kernel=kernel_rough, normalize_y=True, n_restarts_optimizer=9,
    random_state=42)

#fit the model

gpr_rough.fit(X, y)

print(gpr_rough.kernel_) #to see the parameters chosen by the model
print('Log marginal likelihood (nu=0.5): ',gpr_rough.log_marginal_likelihood_value_)

# COMMAND ----------

#initialise the GP model - nu = 2.5 (smooth)

kernel_smooth = Matern(length_scale=0.09, length_scale_bounds=(0.07, 1), nu=2.5) + WhiteKernel() #length scale bounds allows optimisation between 0.07 and 1 (distance between points); the model will try to find the best value; lower bound just below the minimum distance between points and upper bound the space width. WhiteKernel() is used to estimate the noise level.
gpr_smooth = GaussianProcessRegressor(kernel=kernel_smooth, normalize_y=True, n_restarts_optimizer=9,
    random_state=42)

#fit the model

gpr_smooth.fit(X, y)

print(gpr_smooth.kernel_) #to see the parameters chosen by the model
print('Log marginal likelihood (nu=2.5): ',gpr_smooth.log_marginal_likelihood_value_)

# COMMAND ----------

# MAGIC %md
# MAGIC We can see it's different from Function 1 - for this function the model selects length_scale and it does not throw a comment.
# MAGIC nu controls the smoothness of the surrogate function; I ran the model with 3 different values for nu (0.5, 1.5, 2.5) and used the log marginal likelihood to evaluate the best gpr score. The difference between them is within 0.2, which is very small. Given that we only have 10 observations, and that the description of the objective function implies data is not smooth, I did not use nu=2.5 (that assumes a smooth shape), I used nu=1.5 which is an intermediate value. I will re-assess the effect of these parameters in the next runs, as we get more observations.
# MAGIC This time we have a warning for the noise_level parameter. This might also be due to having only 10 observations. Will re-assess in the next runs.

# COMMAND ----------

# Create a grid of possible candidate points across the 2D search space
x1 = np.linspace(0, 0.999999, 101)
x2 = np.linspace(0, 0.999999, 101)

X1, X2 = np.meshgrid(x1, x2)

# Convert the grid into pairs [x1, x2] for the GP
X_candidates = np.column_stack((X1.ravel(), X2.ravel()))


#predict the output
mean, std = gpr.predict(X_candidates, return_std=True)


# COMMAND ----------

print('Min uncertainty: ',std.min())
print('Max uncertainty: ',std.max())

# COMMAND ----------

# MAGIC %md
# MAGIC There are clearly areas with higher uncertainty. I selected UCB to balance exploration with exploitation. The description implies that the objective function has many peaks, so we don't want to be 'stuck' in a false maximum.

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
print('Nu (smoothness parameter): ', gpr.kernel_.k1.nu)
print('Noise level: ', gpr.kernel_.k2.noise_level)



# COMMAND ----------

#plot initial observations with the new candidate - week 1

plt.scatter(X[:, 0], X[:, 1], c=y, s=100, label='Initial observations')
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.colorbar(label='Output (y)')
plt.xlabel('x1')
plt.ylabel('x2')
plt.title('Function 2: Initial observations and week 1 query candidate')

plt.scatter(best_candidate[0], best_candidate[1], marker='*', c='red', s=200, label='Week one query')
plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.3))
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Is this query favouring exploitation? it's closer to the initial best value. Should I increase exploration with a larger beta?

# COMMAND ----------

#calculate the UCB - large beta
beta_large = 2.58 #exploration-exploitation trade-off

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
print('Nu (smoothness parameter): ', gpr.kernel_.k1.nu)
print('Noise level: ', gpr.kernel_.k2.noise_level)


# COMMAND ----------

#plot initial observations with the new candidate_large - week 1

plt.scatter(X[:, 0], X[:, 1], c=y, s=100, label='Initial observations')
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.colorbar(label='Output (y)')
plt.xlabel('x1')
plt.ylabel('x2')
plt.title('Function 2: Initial observations and week 1 query candidate')

plt.scatter(best_candidate_large[0], best_candidate_large[1], marker='*', c='red', s=200, label='Week one query')
plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.3))
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Both values of beta give an output value closer to the current maximum, so it does seem that the model is favouring exploitation. I tried a larger beta to favour exploration more.

# COMMAND ----------

#calculate the UCB - large beta
beta_large_2 = 15 #exploration-exploitation trade-off

acquisition_function_large_2 = mean + beta_large_2 * std

#select best candidate
best_ucb_idx_large_2 = np.argmax(acquisition_function_large_2)

best_candidate_large_2 = X_candidates[best_ucb_idx_large_2]
candidate_submission_large_2 = "-".join(f'{v:.6f}' for v in best_candidate_large_2)

print('Best candidate: ', candidate_submission_large_2)
print('Predicted mean: ', mean[best_ucb_idx_large_2])
print('Predicted std: ', std[best_ucb_idx_large_2])
print('UCB value: ', acquisition_function_large_2[best_ucb_idx_large_2])
print('Exploration - exploitation parameter: ', beta_large_2)
print('Length scale: ', gpr.kernel_.k1.length_scale)
print('Nu (smoothness parameter): ', gpr.kernel_.k1.nu)
print('Noise level: ', gpr.kernel_.k2.noise_level)


# COMMAND ----------

#plot initial observations with the new candidate_large - week 1

plt.scatter(X[:, 0], X[:, 1], c=y, s=100, label='Initial observations')
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.colorbar(label='Output (y)')
plt.xlabel('x1')
plt.ylabel('x2')
plt.title('Function 2: Initial observations and week 1 query for submission')

plt.scatter(best_candidate_large_2[0], best_candidate_large_2[1], marker='*', c='red', s=200, label='Week one query')
plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.3))
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC With a larger beta (15) the uncertainty is close to the model maximum uncertainty, although the predicted output is still lower than the current known maximum output. 
# MAGIC I will select the candidate from the beta = 15 run, as we are only in run 1 and don't want to be 'stuck' in a potential maximum value this early, especially in a function that might have several peaks (as implied by the description).

# COMMAND ----------

# MAGIC %md
# MAGIC ##Week 1 reflection: 
# MAGIC
# MAGIC ####Principle used:
# MAGIC I used a Gaussian Process (GP) with Matern and WhiteKernel kernels, to control smoothness and noise, as it is implied in the function description. UCB was used as acquisition function, to balance exploration and exploitation. Given the assumption of multiple-peak function, I favoured exploration in this first run, by choosing a large beta, so the query falls where the surrogate model's uncertainty is close to its maximum. Unlike function 1, the model was able to find an optimum length_scale parameter for function 2, therefore I trusted it as a good approach for the initial run.
# MAGIC
# MAGIC ####Function challenge assessment
# MAGIC Although the description implies a noisy and bumpy function, with 10 observations the surrogate model did not confirm the noisy, bumpy assumption. This was seen by the very small difference in GPR score obtained when running the model with three different nu values (0.5, 1.5, 2.5), not giving a clear indication of rough or bumpy function as expected. For the noise, the optimised noise_level parameter selected by the model was the lowest possible which raised a warning. This indicates that with these few points the model was not able to distinguish noise from signal.
# MAGIC Also, the model seems to be favouring exploitation around the current best value. A large beta (15) was necessary to 'force' exploration around areas of maximum uncertainty.
# MAGIC Information about the number of peaks would have been useful, to guide the selection of the smoothness parameter.
# MAGIC
# MAGIC ####Strategy
# MAGIC In future rounds I will keep assessing the smoothness and noise parameters, to assess if with more observations the noisy and bumpy assumptions are upheld. I will also assess how the model balances exploration with exploitation with varying values of beta, lowering its value in future rounds as I've explored the space and exploitation becomes more important. This will also be informed by confirmation or not of the smoothness and noise assumptions; if the function is confirmed to be noisy and bumpy then I'll keep favouring exploration in the initial runs.
# MAGIC
# MAGIC ####Values log
# MAGIC Best candidate - query submitted:  0.959999-0.140000\
# MAGIC Predicted mean:  0.26037901766813876\
# MAGIC Predicted std:  0.22436947832050813\
# MAGIC UCB value:  3.625921192475761\
# MAGIC Exploration - exploitation parameter:  15\
# MAGIC Length scale:  0.1284907165986328\
# MAGIC Nu (smoothness parameter):  1.5\
# MAGIC Noise level:  9.999999999999997e-06\
# MAGIC Best input: [0.70263656 0.9265642 ]\
# MAGIC Best output: 0.6112052157614438\
# MAGIC Number of observations used:  10

# COMMAND ----------

##Week one values log

print('Best candidate - query submitted: ', candidate_submission_large_2)
print('Predicted mean: ', mean[best_ucb_idx_large_2])
print('Predicted std: ', std[best_ucb_idx_large_2])
print('UCB value: ', acquisition_function_large_2[best_ucb_idx_large_2])
print('Exploration - exploitation parameter: ', beta_large_2)
print('Length scale: ', gpr.kernel_.k1.length_scale)
print('Nu (smoothness parameter): ', gpr.kernel_.k1.nu)
print('Noise level: ', gpr.kernel_.k2.noise_level)

print("Best input:", X[best_idx]) #original best input
print("Best output:", y[best_idx]) #original best output

print('Number of observations used: ', len(y))