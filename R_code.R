# This is the relevant R code for the project

#Load Packages 
library(readr)
library(dplyr)
library(spam)
library(caret)
library(PerformanceAnalytics)
library(ggplot2)


# Import data set: 
student_data <- read.csv("data.csv", sep = ";", check.names = FALSE)
head(student_data)

# EDA: 
# Summary Statistics 
summary(student_data)

# Dimensions of the data set 
dim(student_data)

# Examine the structure of the data set 
str(student_data)

# Check for missing values 
colSums(is.na(student_data))

# Check for duplicates 
sum(duplicated(student_data))

# The Distribution of the dependent variable 
table(student_data$Target)

# Proportion Distribution of the Target Variable
prop.table(table(student_data$Target)) * 100

# Pie Chart showing the distribution of the Target Variable
slices <- c(1421, 794, 2209)
labels <- c("Dropout", "Enrolled", "Graduated")
pct <- round(slices/sum(slices)*100, digits = 2) # Calculate the percentages 
labels <- paste(labels, pct) # Concatenate the labels to the percentages
labels <- paste(labels, "%", sep = "") # Add the % sign to the labels 
pie(slices, labels = labels, col = rainbow(length(labels)), 
    main = "Pie Chart of Student Outcomes")

# Calculate the Correlation between the covariates 
chart.Correlation(subset(student_data, select = c("Admission grade", 
                  "Previous qualification (grade)","Age at enrollment",
                  "Curricular units 1st sem (grade)", "Curricular units 2nd sem (grade)")), 
                  histogram = TRUE, pch = 1)

# Calculate Pearson correlation
numerical_data <- student_data[, c("Admission grade","Previous qualification (grade)",
                                   "Age at enrollment","Curricular units 1st sem (grade)",
                                   "Curricular units 2nd sem (grade)")]
cor(numerical_data, use = "complete.obs",
    method = "pearson")
