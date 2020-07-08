import setuptools

with open("README.md", "r") as fh:
    long_description = fh.read()

setuptools.setup(
    name="text2img", # Replace with your own username
    version="0.1.9",
    author="Satyajit Kumar",
    author_email="ammesatyajit@gmail.com",
    description="Test2img, a package to convert text to images",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/ammesatyajit/text2img",
    packages=setuptools.find_packages(),
    install_requires=[
        'lz4',
        'torch>=1.5.1',
        'skimage',
        'spacy',
        'pickle'
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "unlicensed",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.6',
)