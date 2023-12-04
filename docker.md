To create a Docker image for your FastAPI application that serves the MLflow model, follow these steps:

1. **Write a Dockerfile**: This file contains instructions to build the Docker image.

2. **Build the Docker Image**: Use the Docker CLI to build the image from the Dockerfile.

3. **Run the Docker Container**: Start a container from your image.

### Dockerfile

Here's a basic `Dockerfile` for your FastAPI application:

```Dockerfile
# Use an official Python runtime as a parent image
FROM python:3.8-slim

# Set the working directory in the container
WORKDIR /usr/src/app

# Copy the current directory contents into the container at /usr/src/app
COPY . /usr/src/app

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Make port 8000 available to the world outside this container
EXPOSE 8000

# Define environment variable
ENV MODEL_URI=your_model_uri_here

# Run app.py when the container launches
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

In this Dockerfile:

- `python:3.8-slim` is used as the base image.
- Your application's files are copied into the container.
- Dependencies are installed using `pip`.
- The container exposes port 8000.
- The `MODEL_URI` environment variable is set (you should replace `your_model_uri_here` with your actual model URI).
- Finally, the FastAPI application is run using `uvicorn`.

### Requirements File

Ensure you have a `requirements.txt` file in your project directory with all the necessary packages:

```
fastapi
uvicorn
mlflow
pydantic
```

### Building and Running the Docker Image

With the `Dockerfile` and `requirements.txt` in your project directory, run these commands in the terminal:

1. **Build the Docker Image:**
   ```
   docker build -t my-fastapi-mlflow-app .
   ```

2. **Run the Docker Container:**
   ```
   docker run -p 8000:8000 my-fastapi-mlflow-app
   ```

This will build the image with the tag `my-fastapi-mlflow-app` and then run it, mapping port 8000 of the container to port 8000 on your host machine.

After running these commands, your FastAPI application should be accessible at `http://localhost:8000`. 

Remember to ensure your MLflow model URI is accessible from within the Docker container. If it's a local path, you might need to adjust the Docker setup to ensure the model files are included in the image or accessible via a mounted volume.