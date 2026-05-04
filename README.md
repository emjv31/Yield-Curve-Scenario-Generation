## A conditional-GAN Convolutional Neural Network (cGAN-CNN) model for Yield curve scenario generation

In this project a **cGAN using a 1D-CNN** architecture is implemented in order to generate 10 realistic sequences of 10-days yield curve scenarios. The dataset consists of daily yield data for different maturities over the period 1990-2024. The approach combines statistical, time-series and AI methods. 

After cleaning and reshaping the dataframe, a Gaussian hidden markov model algorithm is applied to the monthly rolling volatility of the log-returns of the 3M yield. Based on this information, I have then obtained the 3 principal components - that can be interpreted as their level, slope and curvature - of yield data via PCA (typically they explain around 95% of the variability of the original data. This is a std spproach in the literature) and for eahc component I have computed the Kalman filtered estimates so as to remove the noise create a meaningful set of (latent) infomation for the GAN model. The cGAN framework conditions botht the generator and the discrimnator on the kalman states and the market regime indicator. 
For learning the structural and temporal pattern of yield data, the cGAN model has been trained using a 1D-CNN and a standard binary loss function (BCE loss) on the obtained normalised sequences. The GAN architecture has been implemented in PyTorch.
Realistic yield curve scenarios are generated after inverting the transformations applied to the sequences for the PCA and the training.

In the preprocessing step, I **assume** that: the 3M yield is a good proxy for short-term fluctuations, the optimal number of regimes is two, and I set the number of factors (i.e. principal components) for the PCA algorithm equal to three. The cGAN has been trained with 1000 epochs using Adam for the optimisation. Other fixed parameters for the training of the GAN are 

The files **preprocessing.py** and **utils_gan.py** contain the main functions to perform PCA and Kalman filtering by market regimes, and the cGAN architecture useful for trianing the model, respectively. The notebook cGAN_yield_pipeline_EM is written for execution purposes and so can be used to obtain/show the results ofthe analysis. 

The yield curve scenarios obtained as an example for a specific market regime (0 in this case which can be intended as a bullish state), with the corresponding distributions over different maturities, are plotted using boxplots - see figure mcyield.png for the output

A preliminary check to evaluate if the GAN is learning well in the latent PCA domain (which is the space, by assusmption, where we are training the cGAN) is to compare the shape of the GAN geenrated yield curve scenarios with the real/true curves after applying scaler+PCA+inverse transform. If they are similar then the prosposed GAN learns well in the latent PCA space. 


This work is intedend as a benchmark for generating yield curve scenarios. Extensions and future research can focus on several directions.
