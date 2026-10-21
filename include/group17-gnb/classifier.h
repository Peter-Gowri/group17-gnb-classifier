// classifier.h -- MEMBER 7. Abstract base class: the "contract" every classifier in this project must follow.
// Week 3 OOP: GaussianNB inherits from it (inheritance) and is used through a Classifier pointer (polymorphism).
#pragma once
#include <string>
#include "types.h"

class Classifier {
public:
    virtual ~Classifier() {}                                   // virtual: deleting through a base pointer is safe

    // pure virtual = no body here, every derived class MUST provide its own version
    virtual void   fit(const Matrix& X, const Labels& y) = 0;
    virtual int    predict(const Vector& x) const = 0;
    virtual Labels predict(const Matrix& X) const = 0;
    virtual Vector predictProba(const Vector& x) const = 0;
    virtual Matrix predictProba(const Matrix& X) const = 0;
    virtual std::string name() const = 0;

    // ordinary public getters, shared by all children (encapsulation: the data below is not public)
    bool isFitted() const { return fitted_; }
    int numClasses() const { return numClasses_; }
    int numFeatures() const { return numFeatures_; }

protected:  // visible to child classes (GaussianNB), hidden from the rest of the program
    bool fitted_ = false;
    int numClasses_ = 0;
    int numFeatures_ = 0;
};
