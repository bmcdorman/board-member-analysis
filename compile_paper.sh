#!/bin/bash

# Script to compile the LaTeX paper
# Requires pdflatex to be installed

echo "Compiling LaTeX paper..."

# Compile the document
pdflatex board_criteria_clustering_paper.tex

# Run again to resolve cross-references
pdflatex board_criteria_clustering_paper.tex

# Clean up auxiliary files
rm -f *.aux *.log *.out *.toc

echo "Compilation complete! Check board_criteria_clustering_paper.pdf"
