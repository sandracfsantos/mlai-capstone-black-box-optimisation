# Databricks notebook source
# MAGIC %md
# MAGIC #Function 1
# MAGIC
# MAGIC Input: 2D array 
# MAGIC
# MAGIC Output: 1D array 
# MAGIC
# MAGIC Optimisation goal: Maximise
# MAGIC
# MAGIC ###Descriptions of sample applications: 
# MAGIC Detect likely contamination sources in a two-dimensional area, such as a radiation field, where only proximity yields a non-zero reading. The system uses Bayesian optimisation to tune detection parameters and reliably identify both strong and weak sources.

# COMMAND ----------

# MAGIC %md
# MAGIC The discription might indicate that the function might have more than one peak ('...strong and weak sources.')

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
plt.title('Function 1: Best output over iterations')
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
plt.title('Function 1: Initial observations')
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
# MAGIC #####Optimisation approach
# MAGIC Most observed outputs are very close to zero.
# MAGIC The observation that is clearly not zero is negative, therefore not the current maximum.
# MAGIC The highest observed value is 7.71e-16, which is also very close to zero.
# MAGIC
# MAGIC I will use Baysean optimisation with Gaussian Process (GP) as the surrogate model. The variables are numerical continual and dimentionality < 10, therefore is it appropriate for this optimisation problem. The GP provides uncertainty estimates which can be used by the acquisition function. 
# MAGIC I will use normalize_y=True so that the observed output values are normalised when fitting the GP. This is consistent with using a zero-mean prior for the GP.
# MAGIC Because most initial outputs values are very close to zero, we don't have enough information at this stage to know where the positive maximum might be. This suggests that exploration is important at this stage. For this reason I will use the UCB acquistion function, as it balances exploitation of areas with higher predicted values with exploration of areas with greater uncertainty.
# MAGIC

# COMMAND ----------

#initialise the GP model

kernel = RBF(length_scale=0.09, length_scale_bounds=(0.05, 1)) #length scale bounds allows optimisation between 0.05 and 1; the model will try to find the best value; lower bound just below the minimum distance between points and upper bound the space width.
gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=9,
    random_state=42)



# COMMAND ----------

#fit the model

gpr.fit(X, y)

print(gpr.kernel_) #to see the parameters chosen by the model

# COMMAND ----------

# MAGIC %md
# MAGIC The comment on the lenght_scale is due to the outputs beeing nearly zero.
# MAGIC
# MAGIC The optimiser selected the lower length-scale bound (0.05) and raised a convergence warning. This is expected: most observations are about zero, so the data favour very short-range variation. I didn't lower the bound further, because below the typical spacing between samples (about 0.096) the GP can't share information between them and the uncertainty becomes flat across the space.
# MAGIC
# MAGIC  As more observations are collected, I'll check whether the fitted length scale moves away from the bound."

# COMMAND ----------

#The fitted length scale reached the lower bound of 0.01, and the model warning indicated that a smaller value might provide a better fit. I therefore extended the lower bound rather than fixing the length scale at 0.01.

#initialise the GP model

#kernel2 = RBF(length_scale=1.0, length_scale_bounds=(1e-4, 1e1)) #length scale bounds allows optimisation between 0.0001 and 10; the model will try to find the best value
#gpr2 = GaussianProcessRegressor(kernel=kernel2, normalize_y=True, n_restarts_optimizer=9,
    #random_state=42)

# COMMAND ----------

#fit the model2

# gpr2.fit(X, y)

# print(gpr2.kernel_) #to see the parameters chosen by the model

# COMMAND ----------

# MAGIC %md
# MAGIC From testing with other values.
# MAGIC
# MAGIC If we lower the bound, the model again selected the lower length-scale bound after extending it from 0.01 to 0.0001. This suggests that the observed data favour very short-range variation. Given the limited number of initial observations, I did not reduce the bound further.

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
# MAGIC The min and max uncertainty are equal, meaning the model is equally uncertain everywhere.

# COMMAND ----------


#calculate the UCB
beta = 1.96 #exploration-exploitation trade-off

acquisition_function = mean + beta * std

#select best candidate
best_ucb_idx = np.argmax(acquisition_function)

best_candidate = X_candidates[best_ucb_idx]

print('Best candidate: ', np.around(best_candidate,6))
print('Predicted mean: ', mean[best_ucb_idx])
print('Predicted std: ', std[best_ucb_idx])
print('UCB value: ', acquisition_function[best_ucb_idx])


# COMMAND ----------

# MAGIC %md
# MAGIC Using GP the best candidate point is very close to the current best point, which would favour exploitation. At this early stage we need to balance exploitation with exploration.
# MAGIC Therefore I will a visual representation of the data to select a point in an area of the space that has not been explored.

# COMMAND ----------

#finding the candidate using the list of candidate points accross the space

#distance from every candidate to every sample; minimum distance across each row
candidates_dist = cdist(X_candidates, X).min(axis=1)

#best candidate = candidate with max distance
best_dist_idx = np.argmax(candidates_dist)
best_candidate_dist = X_candidates[best_dist_idx]

print('Best candidate (distance criteria): ', np.around(best_candidate_dist, 6))
print('Predicted mean (distance criteria): ', mean[best_dist_idx])
print('Predicted std (distance criteria): ', std[best_dist_idx])
print('Distance form candidate to nearest point: ', candidates_dist[best_dist_idx])


# COMMAND ----------

#if exploring the unexplored area in the 'center' of the space

candidates_dist_edge = np.minimum(X_candidates, 1 - X_candidates).min(axis=1)

candidate_score = np.minimum(candidates_dist, candidates_dist_edge)
best_centre_idx = np.argmax(candidate_score)
best_candidate_centre = X_candidates[best_centre_idx]

candidate_submission = "-".join(f'{v:.6f}' for v in best_candidate_centre)

print(f'Best candidate for submission (center criteria): ', candidate_submission)
print('Predicted mean (center criteria): ', mean[best_centre_idx])
print('Predicted std (center criteria): ', std[best_centre_idx])
print('Distance form candidate to nearest point: ',candidates_dist[best_centre_idx])
print('Distance form candidate to nearest edge: ',candidates_dist_edge[best_centre_idx])
print('Best candidate score (center criteria): ', candidate_score[best_centre_idx])


# COMMAND ----------

#plot initial observations with the new candidate - week 1

plt.scatter(X[:, 0], X[:, 1], c=y, s=100, label='Initial observations')
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.colorbar(label='Output (y)')
plt.xlabel('x1')
plt.ylabel('x2')
plt.title('Function 1: Initial observations and week 1 query')

plt.scatter(best_candidate_centre[0], best_candidate_centre[1], marker='*', c='red', s=200, label='Week one query')
plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.3))
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ##Week 1 reflection: 
# MAGIC
# MAGIC #####Principle used:
# MAGIC I started with Bayesian optimisation with Gaussian Process (GP) as the surrogate model. The variables are numerical continuous and dimensionality < 10, therefore it is appropriate for this optimisation problem. The GP provides uncertainty estimates which can be used by the acquisition function. Following the tutor's advice, I used normalize_y=True so the outputs are centred around zero before fitting. This matches the GP's default assumption of a zero mean. It also rescales the outputs, which helps here because the values are very small. Because most initial output values are very close to zero, we don't have enough information at this stage to know where the positive maximum might be. This suggests that exploration is important at this stage. For this reason I used the UCB acquisition function, as it balances exploitation of areas with higher predicted values with exploration of areas with greater uncertainty.
# MAGIC
# MAGIC However the results showed that using GP the best candidate point is very close to the current best point, which is also near-zero, this would favour exploitation around that point and would not be useful. At this early stage we need to balance exploitation with exploration. Therefore I used exploration through diversity/space-filling. I calculated the point that maximises the distance to the nearest sample and nearest edge, to select a point in an area of the space that has not been explored.
# MAGIC
# MAGIC I pondered between selecting a point in the area furthest away from all current observations and the 'empty' area closer to the centre. The point in the area furthest away from all current observations is at the top left corner, right at the edge of space. I made an assumption that the sources are more likely to be inside the space, and selected the empty area at the centre.
# MAGIC
# MAGIC ####Function challenge assessment
# MAGIC This function was quite challenging because almost all initial observations are near-zero.
# MAGIC The length_scale was always at the lower boundary limit I allowed. When I allowed very small length scales (0.01 and 0.0001), the uncertainty was the same everywhere and UCB could not choose a meaningful point. I therefore set the lower limit to 0.05, a little below the distance between my samples (about 0.1), so that each observation informs the area around it. With this setting the uncertainty varied across the space, but UCB still suggested a point close to an existing observation with an output of about zero. Because all outputs are essentially zero, this would not give much new information, so I chose an exploration point instead. Information about what a negative output means, and if sources are likely to be at the space edges would have helped.
# MAGIC
# MAGIC ####Strategy
# MAGIC In future rounds if the new output continues to be near-zero I will explore other gap areas, potentially the one close to the top left corner. If the output is clearly positive I will run the GP-UCB optimiser with varying beta to balance exploration and exploitation.
# MAGIC I will also monitor the length_scale parameter to see if it changes from 0.05.
# MAGIC
# MAGIC ####Values log
# MAGIC Best candidate for submission (center criteria):  0.400000-0.460000\
# MAGIC Predicted mean (center criteria):  -0.00036060626262883336\
# MAGIC Predicted std (center criteria):  0.0010818187933090686\
# MAGIC Best input: [0.73102363 0.73299988]\
# MAGIC Best output: 7.710875114502849e-16\
# MAGIC Number of observations used:  10

# COMMAND ----------

##Week one values log


print(f'Best candidate for submission (center criteria): ', candidate_submission)
print('Predicted mean (center criteria): ', mean[best_centre_idx])
print('Predicted std (center criteria): ', std[best_centre_idx])


print("Best input:", X[best_idx]) #original best input
print("Best output:", y[best_idx]) #original best output

print('Number of observations used: ', len(y))