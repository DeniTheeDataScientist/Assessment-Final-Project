# This is the relevant R code for the project

#Load Packages 
library(readr)
library(dplyr)
library(spam)
library(caret)
library(PerformanceAnalytics)
library(ggplot2)
library(nnet)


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

train_control <- trainControl(method = "cv", number = 10, classProbs = TRUE, 
                              savePredictions = "final") 


# Generalized Mixed Model - Multinomial 

# Initialize the reference level
# Set 'Graduate' as the reference variable 
training_data$Target <- relevel(training_data$Target, ref = "Graduate") 

# Fit the Mulitnomial Logistic Model
multinom_model <- train(Target ~ ., data = training_data, method = "multinom", 
                        trControl = train_control, metric = "Accuracy")
print(multinom_model)
