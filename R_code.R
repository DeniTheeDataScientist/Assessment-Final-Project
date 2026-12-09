# This is the relevant R code for the project

#Load Packages 
library(readr) 
library(ggplot2)
library(caret)
library(kernlab)


# Import student data set: 
student_data <- read.csv("data.csv", sep = ";", check.names = FALSE)

# Convert specific variables to factors 
# a) Factor Variable List: 
factor_vars <- c(
  "Marital status",
  "Application mode",
  "Course",
  "Daytime/evening attendance\t",
  "Previous qualification",
  "Nacionality",
  "Mother's qualification",
  "Father's qualification",
  "Mother's occupation",
  "Father's occupation",
  "Displaced",
  "Educational special needs",
  "Debtor",
  "Tuition fees up to date",
  "Gender",
  "Scholarship holder",
  "International",
  "Target"
)

# b) Convert to factors
student_data[factor_vars] <- lapply(
  student_data[factor_vars],
  factor
)

# c) Convert Application Order to an ordered factor
student_data$`Application order` <- factor(
  student_data$`Application order`,
  levels = 0:9,
  ordered = TRUE
)

head(student_data) # Show the first 6 observations in the data set 


# CREATE THE TRAINING AND TESTING DATA
#Partition data frame into training and testing sets
set.seed(42)
partition <- createDataPartition(y = student_data$Target, 
                                 times = 1, p = 0.8, list = FALSE)

training_data <- student_data[partition, ] # Training Data
testing_data <- student_data[-partition, ] # Testing Data

#-------------------------------------------------------------------------------

# EXPLORATORY DATA ANALYSIS: 

# Summary Statistics 
summary(training_data)

# Dimensions of the data set 
dim(training_data)

# Examine the structure of the data set 
str(training_data)

# Check for missing values 
colSums(is.na(training_data))

# Check for duplicates 
sum(duplicated(student_data))

# Get the Distribution of the Dependent variable 
table(training_data$Target)

# Get the Proportion Distribution of the Target Variable
prop.table(table(training_data$Target)) * 100

#-------------------------------------------------------------------------------

# DATA VISUALISATION 

# Pie Chart showing the distribution of the Target Variable
slices <- c(1137, 636, 1768)
labels <- c("Dropout", "Enrolled", "Graduated")
pct <- round(slices/sum(slices)*100, digits = 2) # Calculate the percentages 
labels <- paste(labels, pct) # Concatenate the labels to the percentages
labels <- paste(labels, "%", sep = "") # Add the % sign to the labels 
pie(slices, labels = labels, col = topo.colors(length(labels)), 
    main = "Pie Chart of Student Outcomes")

#-------------------------------------------------------------------------------

# CLASSIFICATION MODELS 

# Resampling Methods: K-Fold Cross Validation  
# Use 10-fold Cross Validation as the resampling technique for the classification models 
set.seed(42)
train_control <- trainControl(method = "cv", number = 10, classProbs = TRUE, 
                              savePredictions = "final") 


# 1. Generalized Linear Model - Multinomial Logistic Regression 

# Initialize the Reference Level (Create new training data set)
glm_training_data <- training_data
glm_training_data$Target <- relevel(glm_training_data$Target, ref = "Graduate") # Set 'Graduate' as the reference variable 

# Implement the Mulitnomial Logistic Model
multinom_model <- caret::train(Target ~ ., data = glm_training_data, method = "multinom", 
                        trControl = train_control, metric = "Accuracy")

summary(multinom_model$finalModel) # Show a summary of the Multinomial Final Model 

# Convert the coefficients to odds by taking the exponential of the coefficients
exp(coef(multinom_model$finalModel))

head(round(fitted(multinom_model$finalModel), 2)) # Show the first 6 observations 

# Examine the Cross-validation Performance for the Training Data  
multinom_model$results # Cross-validation Results
multinom_model$results$Accuracy # Mean Cross-Validation Accuracy

# Prediction--------------------------------------------------------------------

# Predict Student Outcomes using the Testing Data  
multinom_predictions <- predict(multinom_model, newdata = testing_data)
head(multinom_predictions) # Show the first 6 predicted results

# Create a Confusion Matrix to Evaluate the Multinomial Model on the Test Data 
multinom_cm <- confusionMatrix(multinom_predictions, testing_data$Target)
print(multinom_cm) # Print the Confusion Matrix 

# For Accuracy and F1-Score
multinom_cm$overall["Accuracy"] # Get the Test Accuracy value
multinom_cm$byClass[, "F1"] # F1-score for each class
mean(multinom_cm$byClass[, "F1"], na.rm = TRUE) # Macro F1-score

#-------------------------------------------------------------------------------

# 2. Support Vector Machine (SVM)

# Implement a SVM model 
svm_model <- caret::train(Target~., data = training_data, method = "svmRadial", 
                   trConrol = train_control,preProcess = c("center", "scale"), 
                   metric = "Accuracy", tuneLength = 5)

summary(svm_model$results) # Show SVM Result Summary 

# Examine the Cross-validation Performance for the Training Data  
max(svm_model$results$Accuracy) # SVM Accuracy value for the best tuning parameter
svm_model$bestTune # View the best tuning parameter

# Visualize the Tuning Parameter 
plot(svm_model)

# Prediction--------------------------------------------------------------------

# Predict Student Outcomes using the Testing Data 
svm_predictions <- predict(svm_model, newdata = testing_data)
head(svm_predictions) # View the first 6 observations 

# Create a Confusion Matrix to Evaluate the SVM Model on the Test Data
svm_cm <- confusionMatrix(svm_predictions, testing_data$Target)
print(svm_cm) # Print the Confusion Matrix 

# For Accuracy and F1-Score
svm_cm$overall["Accuracy"] # Get the Test Accuracy value
svm_cm$byClass[, "F1"] # F1-score for each class
mean(svm_cm$byClass[, "F1"], na.rm = TRUE) # Macro F1-score

#-------------------------------------------------------------------------------

# 3. Random Forest Model 

# Implement a Random Forest 
library(randomForest) # Library for the Random Forest Package 

set.seed(42)
rf_model <- caret::train(Target~., data = training_data, method = "rf", 
                  trControl = train_control, metric = "Accuracy", 
                  tuneLength = 3, ntree = 100)

summary(rf_model$results) # Show Random Forest Result Summary 

# Examine the Cross-validation Performance for the Training Data 
max(rf_model$results$Accuracy) # Random Forest Accuracy value for the best tuning parameter
rf_model$bestTune # View the best tuning parameter

# Visualize the Tuning Parameter 
plot(rf_model)

# Prediction--------------------------------------------------------------------
# Predict Student Outcomes using the Testing Data 
rf_predictions <- predict(rf_model, newdata = testing_data)
head(rf_predictions) # View the first 6 observations

# Create a Confusion Matrix to Evaluate the Random Forest Model on the Test Data
rf_cm <- confusionMatrix(rf_predictions, testing_data$Target)
print(rf_cm) # Print Confusion Matrix

# For Accuracy and F1-Score
rf_cm$overall["Accuracy"] # Get the Test Accuracy value
rf_cm$byClass[, "F1"] # F1-score for each class
mean(rf_cm$byClass[, "F1"], na.rm = TRUE) # Macro F1-score

# Obtain the OOB Error Rate 
tail(rf_model$finalModel$err.rate[, "OOB"], 1)

#-------------------------------------------------------------------------------

# 4. Deep Learning - Artificial Neural Network (ANN)

library(keras3) # Library for the keras3 package
library(tensorflow) # Library for the tensorflow package 

# To select TensorFlow backend 
use_backend("tensorflow") 

# Create Training and Testing data sets with encoded values for the Neural Network 

# Create dummy encoding model
dummy_model <- dummyVars(Target ~ ., data = training_data, fullRank = FALSE)

# Apply dummy encoding to training data
train_x <- predict(dummy_model, newdata = training_data)

# Apply encoding to testing data
test_x <- predict(dummy_model, newdata = testing_data)

# Convert into numerical matrices
train_x <- as.matrix(train_x)
test_x <- as.matrix(test_x)

# Create pre-processing model using training data
preprocess_model <- preProcess(train_x, method = c("center", "scale"))

# Apply standardization to training and test predictors set 
train_x <- predict(preprocess_model, train_x) 
test_x <- predict(preprocess_model,test_x)

# Encoding the Dependent Variable 
# Training Data: 
train_y <- as.integer(factor(training_data$Target,
                             levels = c("Dropout", "Enrolled", "Graduate"))
                      ) - 1L

# Testing Data:
test_y <- as.integer(factor(testing_data$Target, levels = c("Dropout", "Enrolled", "Graduate"))
                     ) - 1L

# Checks to ensure the dimensions for the training and testing data are the same: 
dim(train_x) # Dimension of Training Predictors set 
dim(test_x) # Dimension if Testing Predictors set 

# Checks to ensure the length of the training and testing data are the same: 
length(train_y) # Length of Training set
length(test_y) # Length of Testing set 


# Implement a Artificial Neural Network (ANN)
set.seed(42)
ann_model <- keras_model_sequential()  
ann_model %>% 
  layer_dense(units = 100, activation = 'relu', input_shape = c(ncol(train_x))) %>%
  layer_dense(units = 50, activation = 'relu') %>% 
  layer_dense(units = 15, activation = 'relu') %>%
  layer_dense(units = 3, activation = 'softmax') %>% 
  compile(
    optimizer = optimizer_adam(), 
    loss = "sparse_categorical_crossentropy", 
    metrics = c('accuracy')
  )

summary(ann_model) # Show Artificial Neural Network Summary 

# Train ANN
history <- ann_model %>% fit(x = train_x, y = train_y, epochs = 50, 
                             batch_size = 32, validation_split = 0.2)
plot(history, smooth = FALSE) # Plot showing Training and Validation Performance 

# Evaluate the Testing Data 
ann_model %>% evaluate(x = test_x, y = test_y)

# Prediction -------------------------------------------------------------------

# Predict probabilities using Testing Data
ann_prob_test <- predict(ann_model, test_x)

# Convert probabilities into predicted classes
ann_pred_test <- max.col(ann_prob_test) - 1L

# View first 6 predictions
head(ann_pred_test)

# Convert to Categorical Data 
# Define outcome categories
target_levels <- c("Dropout", "Enrolled", "Graduate")

# Convert predicted classes to factors
ann_predictions <- factor(target_levels[ann_pred_test + 1L], levels = target_levels)

# View predictions
head(ann_predictions)

# Create a Confusion Matrix to Evaluate the Artificial Neural Network on the Test Data
ann_cm <- confusionMatrix(ann_predictions, testing_data$Target)
print(ann_cm) # Print Confusion Matrix

# For Accuracy and F1-Score
ann_cm$overall["Accuracy"] # Get the Test Accuracy value
ann_cm$byClass[, "F1"] # F1-score for each class
mean(ann_cm$byClass[, "F1"], na.rm = TRUE) # Macro F1-score
