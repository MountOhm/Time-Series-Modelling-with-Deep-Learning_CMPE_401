# Time-Series-Modelling-with-Deep-Learning_CMPE_401

## Task #1 - Reproduce the Baseline and Observations 

⛅Time-Series Weather Forecasting

Data Sample:
<img width="858" height="661" alt="image" src="https://github.com/user-attachments/assets/3cec09ca-5511-4aea-9d27-d4608439ee82" />

Train and Validation Results:
Overall, the baseline model isn't quite perfect here. Its results aren't really that great, and we are still getting a validation loss of around 0.14 and a training loss of 0.10. 
<img width="465" height="369" alt="image" src="https://github.com/user-attachments/assets/6d0e360c-5a05-4f7d-9f2f-3ca3b0ed0572" />

Test Results: 
Below are some sample test results. As we can see in some cases the model is really close to the actual target, while in some cases it is quite off and definitely has some room to improve. 
<img width="460" height="764" alt="image" src="https://github.com/user-attachments/assets/bf8df658-2c44-433c-9b73-6cc64f978aa6" />

🗃️Time-series classification with a Transformer model

The dataset consists of univariate timeseries measurements from the FordA engine diagnostic dataset, aimed at determining whether a specific symptom is present in the subsystem. The implemented Transformer architecture applies self-attention mechanism directly to these temporal sequences, bypassing traditional RNN and CNN layer limitations.

Without any hyperparameter tuning, the model effectively captures patterns in the signals to achieve an impressive ~85% testing accuracy, demonstrating that attention-based models are highly capable and robust for timeseries classification tasks.

* Disclaimer During training only about 31/150 Epochs were completed and we did not quite see those train and test reults but could see that eventually it would reach that point as noted in the conclusions. 

<img width="984" height="235" alt="image" src="https://github.com/user-attachments/assets/52e2dd2e-9616-468b-98e0-64997876149d" />


## # Task #2 - Improvement Tasks

Chosen Model to Improve: Timeseries_Weather_Forecasting

Reasoning: While the timeseries classification transformer model is already highly robust and performing exceptionally well in its target application, this weather forecasting model is still in a basic form and requires significant improvements to be practical. Choosing to focus on this weather forecasting model allows for a much higher margin of improvement and provides a clear, valuable opportunity to develop more advanced and accurate forecasting techniques.

- **Imrpoved Model #1**:

- **Stacked Architecture:** Added a second LSTM layer to capture deeper sequential relationships.
- **Increased Hidden Size:** Upgraded the first layer's hidden state to 64 units.
- **Reduced Learning Rate:** Adjusted to 0.0005 for more stable, granular convergence.
- **Optimized Batch Size:** Switched to a batch size of 128 to improve gradient resolution.
  
<img width="490" height="162" alt="image" src="https://github.com/user-attachments/assets/95b193bf-87c5-4d35-ae48-b4f33d71eaba" />

  <img width="462" height="366" alt="image" src="https://github.com/user-attachments/assets/0752ad5a-b662-4511-951d-9492d9359679" />

- **Imrpoved Model #2*: 


## # Task #3 - Benchmark Summary 


## # Task #4 - Analysis and Reflection Questions 

• Which model did you find easier to understand and why?

I found the timeseries weather forecasting model much easier to understand because its baseline architecture is completely barebones and straightforward, unlike the highly complex, fully built-out transformer classification model. Additionally, this notebook includes excellent visual data preprocessing steps, which allowed me to intuitively grasp the relationships within the dataset before feeding it into the network. Ultimately, because the current LSTM model's performance still has significant room for growth, it provides a much clearer and more accessible pathway for making meaningful structural improvements.

• What improvement did you try, and what did you learn from it?




