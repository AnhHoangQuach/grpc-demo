package main

import "fmt"

type UserRepository struct{}

func NewUserRepository() *UserRepository {
	fmt.Println("Creating UserRepository")
	return &UserRepository{}
}

func (r *UserRepository) GetUser(id int) string {
	return fmt.Sprintf("User ID: %d", id)
}

type UserService struct {
	repo *UserRepository
}

func NewUserService(repo *UserRepository) *UserService {
	fmt.Println("Creating UserService")
	return &UserService{repo: repo}
}

func (s *UserService) GetUser(id int) string {
	return s.repo.GetUser(id)
}
