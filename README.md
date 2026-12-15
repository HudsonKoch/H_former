# H_former

**Genomic prediction of non-additive traits for small populations.**

H_former is a set of models and the software to easily run them which is used to generate predictions of an individuals phenotype. These predicitions may be used with other packages to help influence future breeding efforts. 

## Features 

- **H_fomrer with both a linear and FFN finish this uses a combination of attnetion and H to create a learned matrix of importance for each indivudal**
- **DS H_former which trains from the residual of SSGBLUP to attmept to improve apon structure remaining in the data**

## Installation 

Clone the repository from GitHub:

```bash
git clone https://github.com/YOUR_USERNAME/H_former.git
cd H_former
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage 

Import H_former into your python envirnment:

```python
import H_former 
```

## Load in Phenotypes, Genotypes, and Pedigrees

Files of each of these need to be read in, in the specified formate (see below). Genotypic data may have varrying dosages and scaling as long as they reflect a numeric value:

| Phenotypic Data | Genotypic Data | Pedigree Data |
|---|---|---|
| <img src="Docs/Example_Data_Images/Phenotypes.png" alt="Phenotypic data example" width="300"> | <img src="Docs/Example_Data_Images/Genotypes.png" alt="Genotypic data example" width="300"> | <img src="Docs/Example_Data_Images/Pedigree.png" alt="Pedigree data example" width="300"> |

## Reorder IDs

Ensures the IDs are in the same order in the phenotype, genotype, and pedigree files:

```python

```

## Ensure Genotypic Data has no NAs

Ensure the genotypic data doens't have NAs, this can be done with any method you like:

## Build Geno

Build the genotypic converter:

```python
Geno = build_raw_geno(Genos, device=device)
```

## Build Pedigree 

Build the pedigree GAT:

```python
Ped = build_pedigree_graph(Peds, device=device, verbose=False)
```

## Build H matrix 

Build the H matrix this will be used for any of the models, h is a bias for attnetion in the H_former and used as to generate residuals for DS H_former:

```python
H = build_relatedness_bias(pedigree=Peds, genotypes=Genos, id_col="ID", sire_col=SIRE_COL, dam_col=DAM_COL, device=device)
```

## Build Combiner 
