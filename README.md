
Tomato Farming Assistant 
-An end-to-end AI-powered web application that guides tomato farmers through the full crop cycle — from soil analysis to harvest planning — using machine learning, computer vision, and RAG-based advisory.
Features

      Module	                                                       What it Does	                                                                    AI/ML Technologies Used
🔐 Authentication                   Handles farmer signup, login, and profile management.	                                                                   JWT, bcrypt
🌱 Soil Suitability Prediction  	   Analyzes soil conditions and predicts whether the land is suitable for tomato cultivation.	                            XGBoost, SHAP
🍃 Leaf Disease Detection	         Identifies 9 different tomato leaf diseases using an uploaded leaf image.	                                              EfficientNet-B0 (CNN)
🔬 Explainable AI (Grad-CAM)	      Highlights the important regions of the leaf that influenced the disease prediction.	                                  Grad-CAM
🌿 Growth Monitoring             	Detects the plant's growth stage from an image and compares it with the expected stage based on plant age.	             Local Computer Vision, Gemini
💊 Disease Advisory	               Provides stage-specific disease prevention and treatment recommendations in English, Marathi, and Hindi.                 RAG, ChromaDB, Groq LLM
💰 Cost Estimation	               Calculates per-acre cultivation costs, supports editable input rates, and estimates potential profit.                    Rule-Based Engine
🗓️ Farming Roadmap	               Generates a date-based, stage-by-stage farming schedule using the transplanting date.	                                  Agricultural Knowledge Base
📊 Farmer Dashboard	               Displays a complete farm overview, including soil suitability, growth timeline, disease scans, and farming tasks.	       Aggregated REST APIs
