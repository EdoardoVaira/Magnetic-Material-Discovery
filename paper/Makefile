PAPER = main

.PHONY: all clean view

all: $(PAPER).pdf

$(PAPER).pdf: $(wildcard *.tex) references.bib $(wildcard figures/*.pdf)
	latexmk -pdf -interaction=nonstopmode -halt-on-error $(PAPER).tex

view: $(PAPER).pdf
	open $(PAPER).pdf

clean:
	latexmk -C
	rm -f *.bbl *.blg
