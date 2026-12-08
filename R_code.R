# This is the relevant R code for the project

#Load Packages 
library(readr)
library(dplyr)
library(spam)
library(caret)
library(PerformanceAnalytics)
library(ggplot2)
library(nnet)
library(kernlab)
library(keras3)
library(tensorflow)


# Import data set: 
student_data <- read.csv("data.csv", sep = ";", check.names = FALSE)

# Convert specific variables to factors 
# Factor Variable: 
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

# Convert to factors
student_data[factor_vars] <- lapply(
  student_data[factor_vars],
  factor
)

# Convert Application Order to an ordered factor
student_data$`Application order` <- factor(
  student_data$`Application order`,
  levels = 0:9,
  ordered = TRUE
)

# Show the first 6 rows in the data set 
head(student_data)


# Create the Training and Testing Data 
#Using the package "caret", partition data frame into training and testing sets
set.seed(42)
partition <- createDataPartition(y = student_data$Target, 
                                 times = 1, p = 0.8, list = FALSE)

training_data <- student_data[partition, ]
testing_data <- student_data[-partition, ]


# EDA: 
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

# The Distribution of the dependent variable 
table(training_data$Target)

# Proportion Distribution of the Target Variable
prop.table(table(training_data$Target)) * 100

# Pie Chart showing the distribution of the Target Variable
slices <- c(1137, 636, 1768)
labels <- c("Dropout", "Enrolled", "Graduated")
pct <- round(slices/sum(slices)*100, digits = 2) # Calculate the percentages 
labels <- paste(labels, pct) # Concatenate the labels to the percentages
labels <- paste(labels, "%", sep = "") # Add the % sign to the labels 
pie(slices, labels = labels, col = rainbow(length(labels)), 
    main = "Pie Chart of Student Outcomes")

# Calculate the Correlation between the covariates 
chart.Correlation(subset(training_data, select = c("Admission grade", 
                  "Previous qualification (grade)","Age at enrollment",
                  "Curricular units 1st sem (grade)", "Curricular units 2nd sem (grade)")), 
                  histogram = TRUE, pch = 1)

# Calculate Pearson correlation
numerical_data <- training_data[, c("Admission grade","Previous qualification (grade)",
                                   "Age at enrollment","Curricular units 1st sem (grade)",
                                   "Curricular units 2nd sem (grade)")]
cor(numerical_data, use = "complete.obs",
    method = "pearson")

# CLASSIFICATION MODELS 

# Resampling Methods 
# Use 10-fold Cross Validation as the resampling technique for the classification models 

set.seed(42)
train_control <- trainControl(method = "cv", number = 10, classProbs = TRUE, 
                              savePredictions = "final") 


# 1. Generalized Linear Model - Multinomial Logistic Regression 

# Initialize the Reference Level
# Set 'Graduate' as the reference variable 
glm_training_data <- training_data
glm_training_data$Target <- relevel(glm_training_data$Target, ref = "Graduate") 

# Fit the Mulitnomial Logistic Model
multinom_model <- train(Target ~ ., data = glm_training_data, method = "multinom", 
                        trControl = train_control, metric = "Accuracy")

# View a summary of the Multinomial Final Model 
summary(multinom_model$finalModel) 

# Convert the coefficients to odds by taking the exponential of the coefficients
exp(coef(multinom_model$finalModel))

# View the first 6 observations 
head(round(fitted(multinom_model$finalModel), 2))

# Examine the Cross-validation Performance for the Training Data  
multinom_model$results # Cross-validation Results
multinom_model$results$Accuracy # Mean Cross-Validation Accuracy
multinom_model$results$AccuracySD # Cross-Validation Standard Deviation 

# Predict Student Outcomes using the Testing Data  
multinom_predictions <- predict(multinom_model, newdata = testing_data)

# View the first 6 predicted results 
head(multinom_predictions)

# Create a Confusion Matrix to Evaluate the Multinomial Model on the Test Data 
multinom_cm <- confusionMatrix(multinom_predictions, testing_data$Target)
print(multinom_cm)
multinom_cm$overall["Accuracy"] # Get the Test Accuracy value

#--------------------------------------------------------------------------------------------------------
# Reset the Target Variable Reference
training_data$Target <- relevel(training_data$Target, ref = "Dropout")
#--------------------------------------------------------------------------------------------------------

# 2. Support Vector Machine 

# Implement a SVM model 
svm_model <- train(Target~., data = training_data, method = "svmRadial", trConrol = train_control,
                   preProcess = c("center", "scale"), metric = "Accuracy", tuneLength = 5)

# Examine the Cross-validation Performance for the Training Data  
summary(svm_model$results) # SVM Result Summary 
max(svm_model$results$Accuracy) # SVM Accuracy value for the best tuning parameter
max(svm_model$results$AccuracySD) # Cross-Validation Standard Deviation for Best tuning Parameter
svm_model$bestTune # View the best tuning parameter

# Visualize the Tuning Parameter 
plot(svm_model)

# Predict Student Outcomes using the Testing Data 
svm_predictions <- predict(svm_model, newdata = testing_data)
head(svm_predictions) # View the first 6 observations 

# Create a Confusion Matrix to Evaluate the SVM Model on the Test Data
svm_cm <- confusionMatrix(svm_predictions, testing_data$Target)
print(svm_cm)
svm_cm$overall["Accuracy"] # Get the overall accuracy value

# 3. Random Forest Model 

# Implement a Random Forest 
library(caret)
library(randomForest)
set.seed(42)
rf_model <- train(Target~., data = training_data, method = "rf", trControl = train_control, 
                  metric = "Accuracy", tuneLength = 3, ntree = 100)

# Examine the Cross-validation Performance for the Training Data 
summary(rf_model$results) # Random Forest Result Summary 
max(rf_model$results$Accuracy) # Random Forest Accuracy value for the best tuning parameter
max(rf_model$results$AccuracySD) # Random Forest Cross-Validation Standard Deviation for Best tuning Parameter
rf_model$bestTune # View the best tuning parameter

# Visualize the Tuning Parameter 
plot(rf_model)

# Predict Student Outcomes using the Testing Data 
rf_predictions <- predict(rf_model, newdata = testing_data)
head(rf_predictions) # View the first 6 observations

# Create a Confusion Matrix to Evaluate the Random Forest Model on the Test Data
rf_cm <- confusionMatrix(rf_predictions, testing_data$Target)
print(rf_cm)
rf_cm$overall["Accuracy"] # Get the overall accuracy value

# Obtain the OOB Error Rate 
tail(rf_model$finalModel$err.rate[, "OOB"], 1)

# 4. Deep Learning - Artificial Neural Network

# To select TensorFlow backend 
use_backend("tensorflow") 

# Create Training and Testing data sets with encoded values for the Neural Network 

# Create dummy encoding model
dummy_model <- dummyVars(Target ~ ., data = training_data, fullRank = FALSE)

# Apply dummy encoding to training data
train_x <- predict(dummy_model, newdata = training_data)

# Apply same encoding to testing data
test_x <- predict(
  dummy_model,
  newdata = testing_data
)

# Convert into numerical matrices
train_x <- as.matrix(train_x)
test_x <- as.matrix(test_x)

# Create preprocessing model using training data
preprocess_model <- preProcess(
  train_x,
  method = c("center", "scale")
)

# Apply standardisation
train_x <- predict(
  preprocess_model,
  train_x
)

test_x <- predict(
  preprocess_model,
  test_x
)



# Encoding the Dependent Variable 
# Training Data: 
train_y <- as.integer(
  factor(
    training_data$Target,
    levels = c("Dropout", "Enrolled", "Graduate")
  )
) - 1L

# Testing Data:
test_y <- as.integer(
  factor(
    testing_data$Target,
    levels = c("Dropout", "Enrolled", "Graduate")
  )
) - 1L

# Check: 
dim(train_x)
dim(test_x)

length(train_y)
length(test_y)

# Check compatibility: 
stopifnot(
  nrow(train_x) == length(train_y),
  nrow(test_x) == length(test_y),
  ncol(train_x) == ncol(test_x)
)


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
summary(ann_model)

# Train ANN
history <- ann_model %>% fit(x = train_x, y = train_y, epochs = 50, 
                             batch_size = 32, validation_split = 0.2)
plot(history, smooth = FALSE)

# Evaluate the Testing Data 
ann_model %>% evaluate(x = test_x, y = test_y)


# Prediction: 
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

# Confusion Matrix 
ann_cm <- confusionMatrix(ann_predictions, testing_data$Target)
print(ann_cm)
ann_cm$overall["Accuracy"] # Get the overall accuracy value
