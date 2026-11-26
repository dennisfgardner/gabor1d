I to learn more about 1D Gabor filters.
Specifically, I am intersted in applying 1D Gabor filters to raw I/Q data.
I want the project to be in written in python.
To generate data, let's use TorchSig.
We will need to create a virtual environment with `python -m venv venv` and we'll need to create a .gitignore.
I want one module to generate the raw I/Q data with the option to select the modulation type.
For now, let's generate clean signals (i.e. no noise, no fading, etc.)
Another module will generate the 1D Gabor filters.
A main script will then generate data and apply the Gabor filters.
I want a nice visuals to view the the generated data (I/Q time series plots and constellation diagrams), plots to view the 1D Gabor filters, and plots to view the data after the Gabor filter. 
