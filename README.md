# Time-Series-Modelling-with-Deep-Learning_CMPE_401

```mermaid
flowchart TD
    %% Global Styling
    classDef data fill:#E8F5E9,stroke:#2E7D32,stroke-width:2px,color:#000;
    classDef clean fill:#E3F2FD,stroke:#1565C0,stroke-width:2px,color:#000;
    classDef blur fill:#FFF3E0,stroke:#EF6C00,stroke-width:2px,color:#000;
    classDef rl fill:#EDE7F6,stroke:#4527A0,stroke-width:2px,color:#000;
    classDef summary fill:#ECEFF1,stroke:#37474F,stroke-width:2px,color:#000;

    %% Part 0: Data Setup
    subgraph P0 [Part 0: Data Setup & Preprocessing]
        A[Raw Zip File: plates.zip] --> B[Unzip to Local Storage]
        B --> C[train_generator <br/> Clean Images]
        B --> D[test_generator <br/> Validation/Test Splits]
    end
    class P0,A,B,C,D data;

    %% Training Streams
    C --> Stream1[Stream A: Clean Baseline Models]
    C --> PreprocessBlur[Apply Heavy Gaussian Blur <br/> Kernels 7, 11, 15] 
    PreprocessBlur --> Stream2[Stream B: Blurred Robustness Models]
    C --> Stream3[Stream C: Reinforcement Learning Bandits]
    PreprocessBlur --> Stream3

    %% Stream 1: Clean Models
    subgraph S1 [Stream A: Clean Data CNNs]
        Stream1 --> M10[Model 1.0 <br/> Simple Conv + Flatten]
        M10 --> M11[Model 1.1 <br/> Regularized Baseline]
        M11 --> M12[Model 1.2 <br/> Deep Dropout CNN]
        M12 --> M13[Model 1.3 <br/> Multi-Scale Parallel CNN]
    end
    class S1,M10,M11,M12,M13 clean;

    %% Stream 2: Blurred Models
    subgraph S2 [Stream B: Blurred Data CNNs]
        Stream2 --> M20[Model 2.0 <br/> Simple 5x5 Kernel CNN]
        M20 --> M21[Model 2.1 <br/> Resizing & Upscaling CNN]
        M21 --> M22[Model 2.2 <br/> L2-Regularized Spatial CNN]
        M22 --> M34[Model 3.4 <br/> Frozen ResNet50 Transfer]
        M34 --> M35[Model 3.5 <br/> Fine-Tuned EfficientNetB0]
    end
    class S2,M20,M21,M22,M34,M35 blur;

    %% Stream 3: Reinforcement Learning Models
    subgraph S3 [Stream C: Reinforcement Learning Contextual Bandits]
        Stream3 --> M30[Model 3.0 <br/> Vanilla REINFORCE Policy Gradient]
        M30 --> M31[Model 3.1 <br/> High-Reward REINFORCE PG]
        M31 --> M32[Model 3.2 <br/> High-Penalty REINFORCE PG]
        M32 --> M33[Model 3.3 <br/> Clean Baseline PG RL]
    end
    class S3,M30,M31,M32,M33 rl;

    %% Convergence
    M13 --> Eval[Model Performance Metrics & History Plots]
    M22 --> Eval
    M35 --> Eval
    M33 --> Eval

    subgraph Evaluation [Final Output & Analysis]
        Eval --> Match[Validation/Test Loss & Accuracy Evaluation]
        Match --> Report[Interactive License Plate State Predictor]
    end
    class Evaluation,Eval,Match,Report summary;
```

## Task #1 - Reproduce the Baseline and Observations 

⛅Time-Series Weather Forecasting

Data Sample:
<img width="858" height="661" alt="image" src="https://github.com/user-attachments/assets/3cec09ca-5511-4aea-9d27-d4608439ee82" />

Train and Validation Results:
Overall, the baseline model isn't quite perfect here. Its results are ok but there is some room to improve, and we are still getting a validation loss of around 0.14 and a training loss of 0.10. 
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

Reasoning: While the timeseries classification transformer model is already highly robust and performing exceptionally well in its target application, this weather forecasting model is still in a basic form and requires some improvements to be more practical. Choosing to focus on this weather forecasting model allows for a much higher margin of improvement and provides a clear, valuable opportunity to develop more advanced and accurate forecasting techniques.

- **Changed Model #1**:

- **Stacked Architecture:** Added a second LSTM layer to capture deeper sequential relationships.
- **Increased Hidden Size:** Upgraded the first layer's hidden state to 64 units.
- **Reduced Learning Rate:** Adjusted to 0.0005 for more stable, granular convergence.
- **Optimized Batch Size:** Switched to a batch size of 128 to improve gradient resolution.
  
<img width="490" height="162" alt="image" src="https://github.com/user-attachments/assets/95b193bf-87c5-4d35-ae48-b4f33d71eaba" />

  <img width="462" height="366" alt="image" src="https://github.com/user-attachments/assets/0752ad5a-b662-4511-951d-9492d9359679" />

- **Changed Model #2**:

- **Stacked LSTMs:** (Two layered configuration with 64 and 32 units)
- **Dropout Regularization:** (0.2 rate added to prevent overfitting)
- **Scaled Batch Size:** (Increased to 512 for steadier gradients)
- **Optimized Learning Rate:** (Set to 0.001 with the Adam optimizer)

<img width="485" height="210" alt="image" src="https://github.com/user-attachments/assets/9d050108-9d39-449f-b6db-c14e799ee9e5" />

<img width="462" height="361" alt="image" src="https://github.com/user-attachments/assets/b1ac6da8-1879-480c-a44c-ce0cb16269dd" />

## # Task #3 - Benchmark Summary 

### Model Performance Benchmarks

| Model Configuration | Training Loss (MSE) | Validation Loss (MSE) |
| :--- | :---: | :---: |
| **Baseline Model** (Single LSTM, Batch 256, LR 0.001) | 0.1004 | 0.1274 |
| **Improved Model 1** (Stacked LSTM, Batch 128, LR 0.0005) | 0.1002 | 0.1118 |
| **Improved Model 2** (Stacked LSTM + Dropout, Batch 512, LR 0.001) | 0.1225 | 0.1344 |

<img width="1259" height="343" alt="image" src="https://github.com/user-attachments/assets/33bf3b07-3919-4e5f-a73d-e0b22644fc6f" />



## # Task #4 - Analysis and Reflection Questions 

**• Which model did you find easier to understand and why?**

I found the timeseries weather forecasting model much easier to understand because its baseline architecture is completely barebones and straightforward, unlike the highly complex, fully built-out transformer classification model. Additionally, this notebook includes excellent visual data preprocessing steps, which allowed me to intuitively grasp the relationships within the dataset before feeding it into the network. Ultimately, because the current LSTM model's performance still has significant room for growth, it provides a much clearer and more accessible pathway for making meaningful structural improvements.

**• What improvement did you try, and what did you learn from it?**

Model Complexity & Depth: Expanded the neural architecture from a single LSTM layer (baseline) to stacked configurations (both Improved Models) to enable learning deeper spatial-temporal hierarchies.
Regularization & Generalization: Introduced dropout masks (Model 2) to mitigate overfitting during deeper feature extraction.
Optimization Scale: Tuned the training dynamics by adjusting step-size parameters (lowering the learning rate in Model 1) and scaling the batch sizes (from 256 down to 128 for Model 1, and up to 512 for Model 2) to stabilize training trajectories.

Final Reflections
In this notebook, we designed and executed multiple experiments with different LSTM model configurations to forecast weather parameters. Here are the core insights from our benchmark comparison:

**Diminishing Returns with Complexity:** Stacking more LSTM layers (as done in both Improved Model 1 and Improved Model 2) did not produce significant benefits compared to our simple single-layer Baseline Model. Timeseries datasets with stable, periodic structural variations like temperature often benefit more from shallow models that resist memorization.

**Generalization and regularization:** In Improved Model 2, we introduced Dropout to address potential overfitting. However, this addition increased training loss and failed to consistently outshine the simpler models, indicating that regularization did not add value for this scale of dataset and forecasting horizon.

**Hyperparameter Sensitivity**: Modifying batch sizes and learning rates resulted in different convergence profiles, yet ultimately yielded marginal variation in validation loss. This reveals that the model architecture and hyperparameter choices have hit a performance plateau, suggesting that future improvements might require structural changes (such as transformer attention-based models) or richer feature engineering rather than stacking more traditional recurrent layers.




