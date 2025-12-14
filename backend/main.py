import uvicorn

if __name__ == "__main__":
    uvicorn.run(app="server:app" , port=8001 , host="0.0.0.0" , reload=True)